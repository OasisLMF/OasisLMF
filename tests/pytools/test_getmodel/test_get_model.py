from unittest import main, TestCase, mock

import os
import shutil
import tempfile

from oasislmf.pytools.getmodel.manager import get_vulns
from oasislmf.pytools.getmodel.vulnerability import vulnerability_to_parquet
from oasislmf.pytools.common.hashmap import (
    init_dict as hm_init_dict, unpack as hm_unpack, rehash as hm_rehash,
    _try_add_key as hm_try_add_key, index_dtype as hm_index_dtype,
    i_add_key_fail as hm_i_add_key_fail, new_slot_bit as hm_new_slot_bit,
)
from oasis_data_manager.filestore.backends.local import LocalStorage
from oasislmf.pytools.converters.csvtobin.manager import csvtobin

import numpy as np
import pandas as pd


class TestGetVulns(TestCase):

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.vuln_dict_base = {1: 0, 2: 1, 3: 2}  # insertion order: vuln_id -> dense index
        self.vuln_ids_sorted = np.array([1, 2, 3], dtype=np.int32)
        # Build hashmap from sorted vuln ids
        vuln_key_table = np.empty(len(self.vuln_ids_sorted), dtype=np.int32)
        vuln_table = hm_init_dict(len(self.vuln_ids_sorted))
        hm_info, hm_lookup, hm_index = hm_unpack(vuln_table)
        n_unique = hm_index_dtype(0)
        for vid in self.vuln_ids_sorted:
            vuln_key_table[n_unique] = vid
            result = hm_try_add_key(hm_info, hm_lookup, hm_index, vuln_key_table, vid, n_unique)
            while result == hm_i_add_key_fail:
                vuln_table = hm_rehash(vuln_table, vuln_key_table)
                hm_info, hm_lookup, hm_index = hm_unpack(vuln_table)
                result = hm_try_add_key(hm_info, hm_lookup, hm_index, vuln_key_table, vid, n_unique)
            if result & hm_new_slot_bit:
                n_unique += hm_index_dtype(1)
        self.vuln_map = vuln_table
        self.vuln_map_keys = vuln_key_table[:n_unique]
        self.num_intensity_bins = 2
        self.mock_vuln_data = np.array([
            (1, 1, 1, 0.330),
            (1, 1, 2, 0.333),
            (1, 1, 3, 0.337),
            (1, 2, 1, 0.330),
            (1, 2, 2, 0.333),
            (1, 2, 3, 0.337),
            (2, 1, 1, 0.7),
            (2, 1, 2, 0.1),
            (2, 1, 3, 0.2),
            (2, 2, 1, 0.1),
            (2, 2, 2, 0.2),
            (2, 2, 3, 0.7),
            (3, 1, 1, 0.4),
            (3, 1, 2, 0.3),
            (3, 1, 3, 0.3),
            (3, 2, 1, 0.3),
            (3, 2, 2, 0.3),
            (3, 2, 3, 0.4),
            (4, 1, 1, 0.9),
            (4, 1, 2, 0.05),
            (4, 1, 3, 0.05),
            (4, 2, 1, 0.05),
            (4, 2, 2, 0.05),
            (4, 2, 3, 0.9),
        ], dtype=[('vulnerability_id', 'i4'), ('intensity_bin_id', 'i4'), ('damage_bin_id', 'i4'), ('probability', 'f4')])
        self.mock_vuln_adj_data = np.array([
            (33, 1, 1, 0.4),
            (33, 1, 2, 0.3),
            (33, 1, 3, 0.3),
            (2, 1, 1, 0.83),
            (2, 1, 2, 0.08),
            (2, 1, 3, 0.08),
            (2, 2, 1, 0.08),
            (2, 2, 2, 0.08),
            (2, 2, 3, 0.83),
            (0, 2, 1, 0.3),
            (0, 2, 2, 0.3),
            (0, 2, 3, 0.4),
        ], dtype=[('vulnerability_id', 'i4'), ('intensity_bin_id', 'i4'), ('damage_bin_id', 'i4'), ('probability', 'f4')])
        self.expected_outputs = {
            'vuln_array_adj': np.array([[[0.330, 0.330], [0.333, 0.333], [0.337, 0.337]],
                                        [[0.83, 0.08], [0.08, 0.08], [0.08, 0.83]],
                                        [[0.4, 0.3], [0.3, 0.3], [0.3, 0.4]]], dtype=np.float32),
            'vuln_array': np.array([[[0.330, 0.330], [0.333, 0.333], [0.337, 0.337]],
                                    [[0.7, 0.1], [0.1, 0.2], [0.2, 0.7]],
                                    [[0.4, 0.3], [0.3, 0.3], [0.3, 0.4]]], dtype=np.float32),
            'vulns_id': np.array([1, 2, 3], dtype=np.int32),
            'num_damage_bins': 3
        }
        self.ignore_file_type = {"parquet", "bin", "csv"}
        self.vuln_dict_adj = self.create_vuln_dict_from_mock_data(self.mock_vuln_adj_data)

        # create csv file
        df = pd.DataFrame(self.mock_vuln_data)
        csv_path = os.path.join(self.temp_dir, 'vulnerability.csv')
        df.to_csv(csv_path, index=False)

        # create bin + idx file
        csvtobin(
            file_in=os.path.join(self.temp_dir, 'vulnerability.csv'),
            file_out=os.path.join(self.temp_dir, 'vul.bin'),
            idx_file_out=os.path.join(self.temp_dir, 'vul.idx'),
            file_type='vulnerability',
            max_damage_bin_idx=3,
            no_validation=False,
            suppress_int_bin_checks=False,
            zip_files=False
        )

        # create bin file
        bin_path = os.path.join(self.temp_dir, 'vulnerability.bin')
        with open(bin_path, 'wb') as f:
            # Calculate num_damage_bins as the maximum damage_bin_id
            num_damage_bins = np.max(self.mock_vuln_data['damage_bin_id'])

            # Write num_damage_bins as the header
            header = np.array([num_damage_bins], dtype='i4')
            f.write(header.tobytes())

            # Write the mock_vuln_data records
            for record in self.mock_vuln_data:
                f.write(record.tobytes())

        # create parquet file
        vulnerability_to_parquet(self.temp_dir)

        # create adjustment csv file
        df_adj = pd.DataFrame(self.mock_vuln_adj_data)
        csv_path_adj = os.path.join(self.temp_dir, 'vulnerability_adj.csv')
        df_adj.to_csv(csv_path_adj, index=False)
        self.static_path = self.temp_dir

    @staticmethod
    def create_vuln_dict_from_mock_data(mock_vuln_adj_data):
        vuln_dict = {}
        for record in mock_vuln_adj_data:
            vuln_id, intensity_bin_id, damage_bin_id, probability = record
            if vuln_id not in vuln_dict:
                vuln_dict[vuln_id] = []
            vuln_dict[vuln_id].append([intensity_bin_id, damage_bin_id, probability])
        return vuln_dict

    def map_vulns_id_to_indices(self, vulns_id):
        """
        Create a mapping from vulnerability IDs to their indices in the vuln_array to compare them.
        """
        return {v_id: idx for idx, v_id in enumerate(vulns_id)}

    def test_get_vulns(self):

        model_storage = LocalStorage(root_dir=self.static_path, cache_dir=None)
        for file_type in ['csv', 'bin', 'parquet']:
            ignore_file_types = self.ignore_file_type - {file_type}
            vuln_array, vulns_id, num_damage_bins = get_vulns(model_storage, self.static_path, self.vuln_map, self.vuln_map_keys,
                                                              self.num_intensity_bins, ignore_file_type=ignore_file_types)
            self.assertIsNotNone(vuln_array)
            self.assertEqual(num_damage_bins, self.expected_outputs['num_damage_bins'])
            for vuln_id in vulns_id:
                expected_index = self.vuln_dict_base[vuln_id]
                actual_index = np.where(vulns_id == vuln_id)[0][0]
                self.assertTrue(np.array_equal(vuln_array[actual_index], self.expected_outputs['vuln_array'][expected_index]))

        ignore_file_types = {'csv', 'parquet'}

        # Test index file: delete vulnerability.bin and rename vul.bin to vulnerability.bin and vul.idx to vulnerability.idx
        os.remove(os.path.join(self.temp_dir, 'vulnerability.bin'))
        os.rename(os.path.join(self.temp_dir, 'vul.bin'), os.path.join(self.temp_dir, 'vulnerability.bin'))
        os.rename(os.path.join(self.temp_dir, 'vul.idx'), os.path.join(self.temp_dir, 'vulnerability.idx'))
        vuln_array, vulns_id, num_damage_bins = get_vulns(model_storage, self.static_path, self.vuln_map, self.vuln_map_keys,
                                                          self.num_intensity_bins, ignore_file_type=ignore_file_types)
        self.assertIsNotNone(vuln_array)
        self.assertEqual(num_damage_bins, self.expected_outputs['num_damage_bins'])
        for vuln_id in vulns_id:
            expected_index = self.vuln_dict_base[vuln_id]
            actual_index = np.where(vulns_id == vuln_id)[0][0]
            self.assertTrue(np.array_equal(vuln_array[actual_index], self.expected_outputs['vuln_array'][expected_index]))

    def test_get_vulns_adj(self):
        model_storage = LocalStorage(root_dir=self.static_path, cache_dir=None)
        for file_type in ['csv', 'bin', 'parquet']:
            ignore_file_types = self.ignore_file_type - {file_type}
            with mock.patch('os.path.exists', return_value=True):
                with mock.patch('oasislmf.pytools.getmodel.manager.analysis_settings_loader', return_value={'vulnerability_adjustments': {
                    'replace_file': str(os.path.join(self.static_path, "vulnerability_adj.csv"))}
                }) as mock_manager, \
                    mock.patch('oasislmf.utils.data.analysis_settings_loader',
                               return_value={'vulnerability_adjustments': {
                                   'replace_file': str(os.path.join(self.static_path, "vulnerability_adj.csv"))}
                               }) as mock_util:
                    vuln_array, vulns_id, num_damage_bins = get_vulns(model_storage, self.static_path, self.vuln_map, self.vuln_map_keys,
                                                                      self.num_intensity_bins, ignore_file_type=ignore_file_types)
                    self.assertIsNotNone(vuln_array)
                    self.assertEqual(num_damage_bins, self.expected_outputs['num_damage_bins'])
                    for vuln_id in vulns_id:
                        expected_index = self.vuln_dict_base[vuln_id]
                        actual_index = np.where(vulns_id == vuln_id)[0][0]
                        self.assertTrue(np.array_equal(vuln_array[actual_index], self.expected_outputs['vuln_array_adj'][expected_index]))

        for file_type in ['csv', 'bin', 'parquet']:
            ignore_file_types = self.ignore_file_type - {file_type}
            with mock.patch('os.path.exists', return_value=True):
                with mock.patch('oasislmf.pytools.getmodel.manager.analysis_settings_loader', return_value={'vulnerability_adjustments': {
                    'replace_file': str(os.path.join(self.static_path, "vulnerability_adj.csv"))}
                }) as mock_manager, \
                    mock.patch('oasislmf.utils.data.analysis_settings_loader',
                               return_value={'vulnerability_adjustments': {
                                   'replace_file': str(os.path.join(self.static_path, "vulnerability_adj.csv"))}
                               }) as mock_util:

                    vuln_array, vulns_id, num_damage_bins = get_vulns(model_storage, self.static_path, self.vuln_map, self.vuln_map_keys,
                                                                      self.num_intensity_bins, ignore_file_type=ignore_file_types)
                    self.assertIsNotNone(vuln_array)
                    self.assertEqual(num_damage_bins, self.expected_outputs['num_damage_bins'])
                    for vuln_id in vulns_id:
                        expected_index = self.vuln_dict_base[vuln_id]
                        actual_index = np.where(vulns_id == vuln_id)[0][0]
                        self.assertTrue(np.array_equal(vuln_array[actual_index], self.expected_outputs['vuln_array_adj'][expected_index]))

        ignore_file_types = {'csv', 'parquet'}

        # Test index file: delete vulnerability.bin and rename vul.bin to vulnerability.bin and vul.idx to vulnerability.idx
        os.remove(os.path.join(self.temp_dir, 'vulnerability.bin'))
        os.rename(os.path.join(self.temp_dir, 'vul.bin'), os.path.join(self.temp_dir, 'vulnerability.bin'))
        os.rename(os.path.join(self.temp_dir, 'vul.idx'), os.path.join(self.temp_dir, 'vulnerability.idx'))
        with mock.patch('os.path.exists', return_value=True):
            with mock.patch('oasislmf.pytools.getmodel.manager.analysis_settings_loader', return_value={'vulnerability_adjustments': {
                'replace_file': str(os.path.join(self.static_path, "vulnerability_adj.csv"))}
            }) as mock_manager, \
                    mock.patch('oasislmf.utils.data.analysis_settings_loader',
                               return_value={'vulnerability_adjustments': {
                                   'replace_file': str(os.path.join(self.static_path, "vulnerability_adj.csv"))}
                               }) as mock_util:
                vuln_array, vulns_id, num_damage_bins = get_vulns(model_storage, self.static_path, self.vuln_map, self.vuln_map_keys,
                                                                  self.num_intensity_bins, ignore_file_type=ignore_file_types)
                self.assertIsNotNone(vuln_array)
                self.assertEqual(num_damage_bins, self.expected_outputs['num_damage_bins'])
                for vuln_id in vulns_id:
                    expected_index = self.vuln_dict_base[vuln_id]
                    actual_index = np.where(vulns_id == vuln_id)[0][0]
                    self.assertTrue(np.array_equal(vuln_array[actual_index], self.expected_outputs['vuln_array_adj'][expected_index]))

    def test_get_vulns_compare(self):
        # First, run the function without any adjustments
        vuln_arrays_no_adj = {}
        vuln_ids_no_adj = {}
        model_storage = LocalStorage(root_dir=self.static_path, cache_dir=None)
        for file_type in ['csv', 'bin', 'parquet']:
            ignore_file_types = self.ignore_file_type - {file_type}
            vuln_array, vulns_id, num_damage_bins = get_vulns(model_storage, self.static_path, self.vuln_map, self.vuln_map_keys,
                                                              self.num_intensity_bins, ignore_file_type=ignore_file_types)
            vuln_arrays_no_adj[file_type] = vuln_array
            vuln_ids_no_adj[file_type] = vulns_id

        # Now, create a mock adjustment that is equivalent to the original data
        vuln_dict_adj = self.create_vuln_dict_from_mock_data(self.mock_vuln_data)

        # Run the function with the mock adjustment
        vuln_arrays_with_adj = {}
        vuln_ids_with_adj = {}

        for file_type in ['csv', 'bin', 'parquet']:
            ignore_file_types = self.ignore_file_type - {file_type}
            with mock.patch('os.path.exists', return_value=True):
                with mock.patch('oasislmf.pytools.getmodel.manager.analysis_settings_loader',
                                return_value={'vulnerability_adjustments': {
                                    'replace_data': vuln_dict_adj}
                                }) as mock_manager, \
                        mock.patch('oasislmf.utils.data.analysis_settings_loader',
                                   return_value={'vulnerability_adjustments': {
                                       'replace_data': vuln_dict_adj}
                                   }) as mock_util:
                    vuln_array, vulns_id, num_damage_bins = get_vulns(model_storage, self.static_path, self.vuln_map, self.vuln_map_keys,
                                                                      self.num_intensity_bins, ignore_file_type=ignore_file_types)
                    vuln_arrays_with_adj[file_type] = vuln_array
                    vuln_ids_with_adj[file_type] = vulns_id

        # Compare the results with and without adjustments
        for file_type in ['csv', 'bin', 'parquet']:
            for vuln_id in vuln_ids_no_adj[file_type]:
                idx_no_adj = np.where(vuln_ids_no_adj[file_type] == vuln_id)[0][0]
                idx_with_adj = np.where(vuln_ids_with_adj[file_type] == vuln_id)[0][0]
                self.assertTrue(np.array_equal(vuln_arrays_no_adj[file_type][idx_no_adj], vuln_arrays_with_adj[file_type][idx_with_adj]))

        ignore_file_types = {'csv', 'parquet'}
        os.remove(os.path.join(self.temp_dir, 'vulnerability.bin'))
        os.rename(os.path.join(self.temp_dir, 'vul.bin'), os.path.join(self.temp_dir, 'vulnerability.bin'))
        os.rename(os.path.join(self.temp_dir, 'vul.idx'), os.path.join(self.temp_dir, 'vulnerability.idx'))
        with mock.patch('os.path.exists', return_value=True):
            with mock.patch('oasislmf.pytools.getmodel.manager.analysis_settings_loader',
                            return_value={'vulnerability_adjustments': {
                                'replace_data': vuln_dict_adj}
                            }) as mock_manager, \
                mock.patch('oasislmf.utils.data.analysis_settings_loader',
                           return_value={'vulnerability_adjustments': {
                               'replace_data': vuln_dict_adj}
                           }) as mock_util:
                vuln_array_idx_adj, vulns_id_idx_adj, num_damage_bins = get_vulns(model_storage, self.static_path, self.vuln_map, self.vuln_map_keys,
                                                                                  self.num_intensity_bins, ignore_file_type=ignore_file_types)
        vuln_array_idx, vulns_id_idx, num_damage_bins = get_vulns(model_storage, self.static_path, self.vuln_map, self.vuln_map_keys,
                                                                  self.num_intensity_bins, ignore_file_type=ignore_file_types)
        for vuln_id in vulns_id_idx:
            idx_no_adj = np.where(vulns_id_idx == vuln_id)[0][0]
            idx_with_adj = np.where(vulns_id_idx_adj == vuln_id)[0][0]
            self.assertTrue(np.array_equal(vuln_array_idx[idx_no_adj], vuln_array_idx_adj[idx_with_adj]))

    def test_get_vulns_zipped(self):
        # zipped bin + idx, read under the ktools names (.z) and under the uncompressed names
        zip_dir = os.path.join(self.temp_dir, 'zipped')
        os.makedirs(zip_dir)
        csvtobin(
            file_in=os.path.join(self.temp_dir, 'vulnerability.csv'),
            file_out=os.path.join(zip_dir, 'vulnerability.bin.z'),
            idx_file_out=os.path.join(zip_dir, 'vulnerability.idx.z'),
            file_type='vulnerability',
            max_damage_bin_idx=3,
            no_validation=False,
            suppress_int_bin_checks=False,
            zip_files=True
        )
        settings_patch = {'vulnerability_adjustments': {'replace_file': str(os.path.join(self.static_path, "vulnerability_adj.csv"))}}
        for bin_name, idx_name in [('vulnerability.bin.z', 'vulnerability.idx.z'), ('vulnerability.bin', 'vulnerability.idx')]:
            run_dir = os.path.join(self.temp_dir, f'run_{bin_name}')
            os.makedirs(run_dir)
            shutil.copy(os.path.join(zip_dir, 'vulnerability.bin.z'), os.path.join(run_dir, bin_name))
            shutil.copy(os.path.join(zip_dir, 'vulnerability.idx.z'), os.path.join(run_dir, idx_name))
            model_storage = LocalStorage(root_dir=run_dir, cache_dir=None)

            vuln_array, vulns_id, num_damage_bins = get_vulns(model_storage, run_dir, self.vuln_map, self.vuln_map_keys,
                                                              self.num_intensity_bins)
            self.assertEqual(num_damage_bins, self.expected_outputs['num_damage_bins'])
            for vuln_id in vulns_id:
                actual_index = np.where(vulns_id == vuln_id)[0][0]
                self.assertTrue(np.array_equal(vuln_array[actual_index], self.expected_outputs['vuln_array'][self.vuln_dict_base[vuln_id]]))

            with mock.patch('os.path.exists', return_value=True), \
                    mock.patch('oasislmf.pytools.getmodel.manager.analysis_settings_loader', return_value=settings_patch), \
                    mock.patch('oasislmf.utils.data.analysis_settings_loader', return_value=settings_patch):
                vuln_array, vulns_id, num_damage_bins = get_vulns(model_storage, run_dir, self.vuln_map, self.vuln_map_keys,
                                                                  self.num_intensity_bins)
            for vuln_id in vulns_id:
                actual_index = np.where(vulns_id == vuln_id)[0][0]
                self.assertTrue(np.array_equal(vuln_array[actual_index], self.expected_outputs['vuln_array_adj'][self.vuln_dict_base[vuln_id]]))

    def test_get_vulns_parquet_handles_many_vulnerability_ids(self):
        # get_vulns built one OR'd pyarrow filter clause per vulnerability_id, which segfaults
        # pyarrow past ~9000 distinct ids. A single "in" filter avoids it.
        n_vulns, n_int, n_dmg = 9500, 2, 2
        rows = ["vulnerability_id,intensity_bin_id,damage_bin_id,probability"]
        for v in range(1, n_vulns + 1):
            rows += [f"{v},1,1,0.6", f"{v},1,2,0.4", f"{v},2,1,0.3", f"{v},2,2,0.7"]
        run_dir = os.path.join(self.temp_dir, 'parquet_many_ids')
        os.makedirs(run_dir)
        csv_path = os.path.join(run_dir, 'vulnerability.csv')
        with open(csv_path, 'w') as f:
            f.write("\n".join(rows) + "\n")
        csvtobin(
            file_in=csv_path,
            file_out=os.path.join(run_dir, 'vulnerability.bin'),
            file_type='vulnerability',
            idx_file_out=None,
            max_damage_bin_idx=n_dmg,
            no_validation=False,
            suppress_int_bin_checks=False,
            zip_files=False,
        )
        vulnerability_to_parquet(run_dir)

        vuln_ids_sorted = np.arange(1, n_vulns + 1, dtype=np.int32)
        vuln_key_table = np.empty(len(vuln_ids_sorted), dtype=np.int32)
        vuln_table = hm_init_dict(len(vuln_ids_sorted))
        hm_info, hm_lookup, hm_index = hm_unpack(vuln_table)
        n_unique = hm_index_dtype(0)
        for vid in vuln_ids_sorted:
            vuln_key_table[n_unique] = vid
            result = hm_try_add_key(hm_info, hm_lookup, hm_index, vuln_key_table, vid, n_unique)
            while result == hm_i_add_key_fail:
                vuln_table = hm_rehash(vuln_table, vuln_key_table)
                hm_info, hm_lookup, hm_index = hm_unpack(vuln_table)
                result = hm_try_add_key(hm_info, hm_lookup, hm_index, vuln_key_table, vid, n_unique)
            if result & hm_new_slot_bit:
                n_unique += hm_index_dtype(1)
        vuln_map = vuln_table
        vuln_map_keys = vuln_key_table[:n_unique]

        model_storage = LocalStorage(root_dir=run_dir, cache_dir=None)
        vuln_array, vulns_id, num_damage_bins = get_vulns(
            model_storage, run_dir, vuln_map, vuln_map_keys, num_intensity_bins=n_int,
            ignore_file_type={'bin', 'csv'},
        )

        self.assertEqual(vuln_array.shape, (n_vulns, n_dmg, n_int))
        self.assertEqual(len(vulns_id), n_vulns)
        for vuln_id in (1, n_vulns // 2, n_vulns):
            actual_index = np.where(vulns_id == vuln_id)[0][0]
            np.testing.assert_allclose(vuln_array[actual_index], [[0.6, 0.3], [0.4, 0.7]], atol=1e-6)

    def test_get_vulns_parquet_matches_bin_path_dimensions(self):
        # vulnerability_to_parquet derived its bin counts from the max id in the data, not the
        # header (damage bins) or footprint (intensity bins), either of which a vulnerability
        # function can legitimately fall short of. Data here only uses ids 1-2 for both; the
        # header declares max_damage_bin_idx=3 and the (simulated) footprint num_intensity_bins=3.
        csv = (
            "vulnerability_id,intensity_bin_id,damage_bin_id,probability\n"
            "1,1,1,0.6\n1,1,2,0.4\n1,2,1,0.3\n1,2,2,0.7\n"
            "2,1,1,0.5\n2,1,2,0.5\n2,2,1,0.2\n2,2,2,0.8\n"
            "3,1,1,0.9\n3,1,2,0.1\n3,2,1,0.1\n3,2,2,0.9\n"
        )
        run_dir = os.path.join(self.temp_dir, 'parquet_dims')
        os.makedirs(run_dir)
        csv_path = os.path.join(run_dir, 'vulnerability.csv')
        with open(csv_path, 'w') as f:
            f.write(csv)
        csvtobin(
            file_in=csv_path,
            file_out=os.path.join(run_dir, 'vulnerability.bin'),
            file_type='vulnerability',
            idx_file_out=None,
            max_damage_bin_idx=3,  # header declares 3; data only reaches damage_bin_id 2
            no_validation=False,
            suppress_int_bin_checks=False,
            zip_files=False,
        )
        vulnerability_to_parquet(run_dir)

        # num_intensity_bins=3 simulates a footprint with more intensity bins than any
        # vulnerability function in this file actually populates (which only reaches 2)
        model_storage = LocalStorage(root_dir=run_dir, cache_dir=None)
        vuln_array, vulns_id, num_damage_bins = get_vulns(
            model_storage, run_dir, self.vuln_map, self.vuln_map_keys, num_intensity_bins=3,
            ignore_file_type={'bin', 'csv'},
        )

        # num_damage_bins must match the header (what the bin path would also report), not the
        # max damage_bin_id (2) actually present in the data
        self.assertEqual(num_damage_bins, 3)
        self.assertEqual(vuln_array.shape, (3, 3, 3))
        expected = {
            1: [[0.6, 0.3, 0.0], [0.4, 0.7, 0.0], [0.0, 0.0, 0.0]],
            2: [[0.5, 0.2, 0.0], [0.5, 0.8, 0.0], [0.0, 0.0, 0.0]],
            3: [[0.9, 0.1, 0.0], [0.1, 0.9, 0.0], [0.0, 0.0, 0.0]],
        }
        for vuln_id in vulns_id:
            actual_index = np.where(vulns_id == vuln_id)[0][0]
            np.testing.assert_allclose(vuln_array[actual_index], expected[int(vuln_id)], atol=1e-6)

    def test_get_vulns_parquet_truncates_when_data_has_more_intensity_bins_than_footprint(self):
        # the reverse of test_get_vulns_parquet_matches_bin_path_dimensions: the parquet file's
        # own num_intensity_bins (derived from the data) is larger than this run's footprint-
        # declared count. load_vulns_bin (the bin path) has no safe handling for this at all --
        # its njit write is unchecked -- so the parquet path truncating instead of crashing is
        # strictly safer, not required to match the bin path's (undefined) behaviour.
        csv = (
            "vulnerability_id,intensity_bin_id,damage_bin_id,probability\n"
            "1,1,1,1.0\n1,2,1,1.0\n1,3,1,1.0\n"
            "2,1,1,1.0\n2,2,1,1.0\n2,3,1,1.0\n"
            "3,1,1,1.0\n3,2,1,1.0\n3,3,1,1.0\n"
        )
        run_dir = os.path.join(self.temp_dir, 'parquet_dims_reverse')
        os.makedirs(run_dir)
        csv_path = os.path.join(run_dir, 'vulnerability.csv')
        with open(csv_path, 'w') as f:
            f.write(csv)
        csvtobin(
            file_in=csv_path,
            file_out=os.path.join(run_dir, 'vulnerability.bin'),
            file_type='vulnerability',
            idx_file_out=None,
            max_damage_bin_idx=1,
            no_validation=False,
            suppress_int_bin_checks=False,
            zip_files=False,
        )
        vulnerability_to_parquet(run_dir)  # meta num_intensity_bins = 3 (max in the data)

        # num_intensity_bins=2 simulates a footprint declaring fewer intensity bins than the
        # vulnerability data actually populates
        model_storage = LocalStorage(root_dir=run_dir, cache_dir=None)
        vuln_array, vulns_id, num_damage_bins = get_vulns(
            model_storage, run_dir, self.vuln_map, self.vuln_map_keys, num_intensity_bins=2,
            ignore_file_type={'bin', 'csv'},
        )

        self.assertEqual(vuln_array.shape, (3, 1, 2))
        for vuln_id in vulns_id:
            actual_index = np.where(vulns_id == vuln_id)[0][0]
            np.testing.assert_allclose(vuln_array[actual_index], [[1.0, 1.0]], atol=1e-6)

    def test_get_vulns_rejects_bin_id_below_one(self):
        # bin ids are 1-based; a 0 written without validation must not wrap to the last bin on load
        bad_data = self.mock_vuln_data.copy()
        bad_data['damage_bin_id'][0] = 0
        csv_dir = os.path.join(self.temp_dir, 'bad_csv')
        os.makedirs(csv_dir)
        pd.DataFrame(bad_data).to_csv(os.path.join(csv_dir, 'vulnerability.csv'), index=False)
        for idx_file in (None, 'vulnerability.idx'):
            run_dir = os.path.join(self.temp_dir, f'bad_{idx_file}')
            os.makedirs(run_dir)
            csvtobin(
                file_in=os.path.join(csv_dir, 'vulnerability.csv'),
                file_out=os.path.join(run_dir, 'vulnerability.bin'),
                idx_file_out=os.path.join(run_dir, idx_file) if idx_file else None,
                file_type='vulnerability',
                max_damage_bin_idx=3,
                no_validation=True,
                suppress_int_bin_checks=True,
                zip_files=False
            )
            with self.assertRaisesRegex(Exception, "lower than 1"):
                get_vulns(LocalStorage(root_dir=run_dir, cache_dir=None), run_dir, self.vuln_map, self.vuln_map_keys,
                          self.num_intensity_bins)
        with self.assertRaisesRegex(Exception, "lower than 1"):
            get_vulns(LocalStorage(root_dir=csv_dir, cache_dir=None), csv_dir, self.vuln_map, self.vuln_map_keys,
                      self.num_intensity_bins)
        with self.assertRaisesRegex(Exception, "lower than 1"):
            vulnerability_to_parquet(os.path.join(self.temp_dir, 'bad_None'))

    def test_vulnerability_to_parquet_rejects_damage_bin_id_above_header_max(self):
        """num_damage_bins is now read from the header (not the data's own max), so a row
        exceeding it is no longer structurally impossible. get_array's upper-bound check must
        catch it -- otherwise the out-of-bounds write lands in the *next* vulnerability_id's
        slice, silently corrupting it (confirmed: without the check, vulnerability_id 2 here
        comes out as [1.0, 0.5] instead of [1.0, 0.0]). csvtobin itself already rejects writing
        such a file (both the idx and no-idx paths check this unconditionally), so the bin file
        is hand-crafted here to represent an externally-generated or pre-existing file instead.
        """
        bad_data = np.array([
            (1, 1, 1, 0.5),
            (1, 1, 4, 0.5),  # damage_bin_id=4 exceeds the header's max_damage_bin_idx=2 below
            (2, 1, 1, 1.0),
        ], dtype=self.mock_vuln_data.dtype)
        run_dir = os.path.join(self.temp_dir, 'bad_upper')
        os.makedirs(run_dir)
        with open(os.path.join(run_dir, 'vulnerability.bin'), 'wb') as f:
            f.write(np.array([2], dtype='i4').tobytes())  # header: max_damage_bin_idx=2
            f.write(bad_data.tobytes())
        with self.assertRaisesRegex(Exception, "bigger that expected maximum"):
            vulnerability_to_parquet(run_dir)

    def test_vulnerability_to_parquet_reads_zipped_pair(self):
        """vulnerability_to_parquet hardcoded vulnerability.bin and had no zlib/.z-detection
        logic at all, unlike get_vulns (which get_vulns now reads per #2176) or the bintocsv
        vulnerability reader. A model shipping only the zipped vulnerability.bin.z/.idx.z pair
        couldn't be converted to parquet at all."""
        import zlib
        from oasislmf.pytools.getmodel.common import (
            VulnerabilityIndex_dtype, VulnerabilityRow_dtype, zvulnerability_filename, zvulnerability_index_filename,
        )

        run_dir = os.path.join(self.temp_dir, 'zipped')
        os.makedirs(run_dir)
        with open(os.path.join(run_dir, zvulnerability_filename), 'wb') as f:
            f.write(np.array([2], dtype='i4').tobytes())  # header: max_damage_bin_idx=2
            offset = 4
            idx_rows = []
            for vid, rows in [(1, [(1, 1, 0.3), (1, 2, 0.7)]), (2, [(1, 1, 0.5), (1, 2, 0.5), (2, 1, 1.0)])]:
                arr = np.array(rows, dtype=VulnerabilityRow_dtype)
                comp = zlib.compress(arr.tobytes())
                f.write(comp)
                idx_rows.append((vid, offset, len(comp), arr.nbytes))
                offset += len(comp)
        np.array(idx_rows, dtype=VulnerabilityIndex_dtype).tofile(os.path.join(run_dir, zvulnerability_index_filename))

        vulnerability_to_parquet(run_dir)

        import pyarrow.parquet as pq
        table = pq.read_table(os.path.join(run_dir, 'vulnerability_dataset.parquet', 'part_0.parquet')).to_pandas()
        self.assertEqual(list(table['vulnerability_id']), [1, 2])
        np.testing.assert_allclose(table['vuln_array'][0], [0.3, 0.0, 0.7, 0.0])
        np.testing.assert_allclose(table['vuln_array'][1], [0.5, 1.0, 0.5, 0.0])

    def _write_zvuln_pair(self, run_dir, blocks, max_damage_bin_idx=2, bin_name='vulnerability.bin.z',
                          idx_name='vulnerability.idx.z'):
        """Write a zipped vulnerability pair from {vuln_id: [(intensity_bin_id, damage_bin_id, prob), ...]}.
        A block given as bytes is written as is, with original_size = len(block)."""
        import zlib
        from oasislmf.pytools.getmodel.common import VulnerabilityIndex_dtype, VulnerabilityRow_dtype

        os.makedirs(run_dir, exist_ok=True)
        idx_rows = []
        with open(os.path.join(run_dir, bin_name), 'wb') as f:
            f.write(np.array([max_damage_bin_idx], dtype='i4').tobytes())
            offset = 4
            for vid, rows in blocks.items():
                if isinstance(rows, bytes):
                    comp, original_size = rows, len(rows)
                else:
                    raw = np.array(rows, dtype=VulnerabilityRow_dtype).tobytes()
                    comp, original_size = zlib.compress(raw), len(raw)
                f.write(comp)
                idx_rows.append((vid, offset, len(comp), original_size))
                offset += len(comp)
        np.array(idx_rows, dtype=VulnerabilityIndex_dtype).tofile(os.path.join(run_dir, idx_name))

    def _read_parquet_vulns(self, run_dir):
        import pyarrow.parquet as pq
        return pq.read_table(os.path.join(run_dir, 'vulnerability_dataset.parquet', 'part_0.parquet')).to_pandas()

    def test_vulnerability_to_parquet_prefers_zipped_pair(self):
        """get_vulns reads the zipped pair over vulnerability.bin when both exist;
        vulnerability_to_parquet must do the same, or the two paths read different data."""
        run_dir = os.path.join(self.temp_dir, 'both')
        self._write_zvuln_pair(run_dir, {1: [(1, 1, 0.3), (1, 2, 0.7)]})
        with open(os.path.join(run_dir, 'vulnerability.bin'), 'wb') as f:
            f.write(np.array([2], dtype='i4').tobytes())
            f.write(np.array([(1, 1, 1, 1.0)], dtype=self.mock_vuln_data.dtype).tobytes())

        vulnerability_to_parquet(run_dir)

        table = self._read_parquet_vulns(run_dir)
        np.testing.assert_allclose(table['vuln_array'][0], [0.3, 0.7])

    def test_zipped_vuln_original_size_not_row_multiple(self):
        """An original_size that isn't a whole number of VulnerabilityRow records (e.g. written with
        a different OASIS_FLOAT) raises a clear error instead of a broadcast error or misaligned rows."""
        run_dir = os.path.join(self.temp_dir, 'bad_size')
        self._write_zvuln_pair(run_dir, {1: [(1, 1, 1.0)]})
        idx_path = os.path.join(run_dir, 'vulnerability.idx.z')
        from oasislmf.pytools.getmodel.common import VulnerabilityIndex_dtype
        idx = np.fromfile(idx_path, dtype=VulnerabilityIndex_dtype)
        idx['original_size'] += 4
        idx.tofile(idx_path)

        with self.assertRaisesRegex(Exception, "not a whole number of"):
            get_vulns(LocalStorage(root_dir=run_dir, cache_dir=None), run_dir, self.vuln_map, self.vuln_map_keys,
                      self.num_intensity_bins)
        with self.assertRaisesRegex(Exception, "not a whole number of"):
            vulnerability_to_parquet(run_dir)

    def test_zipped_vuln_corrupt_block(self):
        """A block that isn't valid zlib names the vulnerability_id and file instead of a bare zlib.error."""
        run_dir = os.path.join(self.temp_dir, 'corrupt')
        self._write_zvuln_pair(run_dir, {1: b'\x00' * 12})

        with self.assertRaisesRegex(Exception, "vulnerability_id 1 failed to decompress .*vulnerability\\.bin\\.z"):
            get_vulns(LocalStorage(root_dir=run_dir, cache_dir=None), run_dir, self.vuln_map, self.vuln_map_keys,
                      self.num_intensity_bins)
        with self.assertRaisesRegex(Exception, "vulnerability_id 1 failed to decompress .*vulnerability\\.bin\\.z"):
            vulnerability_to_parquet(run_dir)

    def test_empty_vulnerability_idx(self):
        """csvtobin writes a 0-byte idx for a header-only csv; loading it reports the missing ids
        (and parquet conversion reports there's nothing to convert) instead of np.memmap's
        "cannot mmap an empty file"."""
        csv_path = os.path.join(self.temp_dir, 'empty_vulnerability.csv')
        with open(csv_path, 'w') as f:
            f.write("vulnerability_id,intensity_bin_id,damage_bin_id,probability\n")
        for zip_files, bin_name, idx_name in [(False, 'vulnerability.bin', 'vulnerability.idx'),
                                              (True, 'vulnerability.bin.z', 'vulnerability.idx.z')]:
            run_dir = os.path.join(self.temp_dir, f'empty_{zip_files}')
            os.makedirs(run_dir)
            csvtobin(
                file_in=csv_path,
                file_out=os.path.join(run_dir, bin_name),
                idx_file_out=os.path.join(run_dir, idx_name),
                file_type='vulnerability',
                max_damage_bin_idx=3,
                no_validation=False,
                suppress_int_bin_checks=False,
                zip_files=zip_files
            )
            self.assertEqual(os.path.getsize(os.path.join(run_dir, idx_name)), 0)
            with self.assertRaisesRegex(Exception, "are missing"):
                get_vulns(LocalStorage(root_dir=run_dir, cache_dir=None), run_dir, self.vuln_map, self.vuln_map_keys,
                          self.num_intensity_bins)

        for zip_files in (False, True):
            with self.assertRaisesRegex(Exception, "no vulnerability rows found"):
                vulnerability_to_parquet(os.path.join(self.temp_dir, f'empty_{zip_files}'))

    def test_incomplete_zipped_vuln_pair(self):
        """Only one of vulnerability.bin.z / vulnerability.idx.z present names the missing file."""
        for present, missing in [('vulnerability.bin.z', 'vulnerability.idx.z'),
                                 ('vulnerability.idx.z', 'vulnerability.bin.z')]:
            run_dir = os.path.join(self.temp_dir, f'only_{present}')
            self._write_zvuln_pair(run_dir, {1: [(1, 1, 1.0)]})
            os.remove(os.path.join(run_dir, missing))
            msg = f"found {present} but not {missing}"

            with self.assertRaisesRegex(FileNotFoundError, msg):
                get_vulns(LocalStorage(root_dir=run_dir, cache_dir=None), run_dir, self.vuln_map, self.vuln_map_keys,
                          self.num_intensity_bins)
            with self.assertRaisesRegex(FileNotFoundError, msg):
                vulnerability_to_parquet(run_dir)

    def _write_indexed_vuln_pair(self, run_dir, zip_files=False):
        """Write the setUp mock data as an indexed pair under the uncompressed names
        vulnerability.bin + vulnerability.idx (as `csvtobin vulnerability -x` does). With
        zip_files=True the blocks are zlib compressed but still saved under those names."""
        os.makedirs(run_dir)
        suffix = '.z' if zip_files else ''
        csvtobin(
            file_in=os.path.join(self.temp_dir, 'vulnerability.csv'),
            file_out=os.path.join(run_dir, 'vulnerability.bin' + suffix),
            idx_file_out=os.path.join(run_dir, 'vulnerability.idx' + suffix),
            file_type='vulnerability',
            max_damage_bin_idx=3,
            no_validation=False,
            suppress_int_bin_checks=False,
            zip_files=zip_files
        )
        if zip_files:
            os.rename(os.path.join(run_dir, 'vulnerability.bin.z'), os.path.join(run_dir, 'vulnerability.bin'))
            os.rename(os.path.join(run_dir, 'vulnerability.idx.z'), os.path.join(run_dir, 'vulnerability.idx'))

    def _assert_parquet_matches_flat_bin(self, run_dir):
        """The parquet dataset and meta written in run_dir match those setUp converted from the
        flat vulnerability.bin holding the same data."""
        import json
        actual, expected = self._read_parquet_vulns(run_dir), self._read_parquet_vulns(self.temp_dir)
        self.assertEqual(list(actual['vulnerability_id']), list(expected['vulnerability_id']))
        for actual_array, expected_array in zip(actual['vuln_array'], expected['vuln_array']):
            np.testing.assert_allclose(actual_array, expected_array)
        with open(os.path.join(run_dir, 'vulnerability_parquet_meta.json')) as f:
            actual_meta = json.load(f)
        with open(os.path.join(self.temp_dir, 'vulnerability_parquet_meta.json')) as f:
            expected_meta = json.load(f)
        self.assertEqual(actual_meta, expected_meta)

    def test_vulnerability_to_parquet_reads_indexed_pair(self):
        """An uncompressed vulnerability.bin + vulnerability.idx (csvtobin -x) holds rows without a
        vulnerability_id, which lives in the idx. vulnerability_to_parquet ignored the idx and read
        the bin as flat rows, misaligning every row (#2363)."""
        run_dir = os.path.join(self.temp_dir, 'indexed')
        self._write_indexed_vuln_pair(run_dir)

        vulnerability_to_parquet(run_dir)

        self._assert_parquet_matches_flat_bin(run_dir)

    def test_vulnerability_to_parquet_reads_zipped_pair_under_uncompressed_names(self):
        """get_vulns reads a compressed pair saved as vulnerability.bin + vulnerability.idx (detected
        by a non-zero original_size in the idx); vulnerability_to_parquet must too."""
        run_dir = os.path.join(self.temp_dir, 'zipped_plain_names')
        self._write_indexed_vuln_pair(run_dir, zip_files=True)

        vulnerability_to_parquet(run_dir)

        self._assert_parquet_matches_flat_bin(run_dir)

    def test_vulnerability_to_parquet_follows_idx_offsets(self):
        """Each idx entry's rows are read from its own offset and size, not in file order: here
        the blocks are stored in the reverse of the idx order, and are of different lengths."""
        from oasislmf.pytools.getmodel.common import VulnerabilityIndex_dtype, VulnerabilityRow_dtype

        run_dir = os.path.join(self.temp_dir, 'indexed_reversed')
        os.makedirs(run_dir)
        block_2 = np.array([(1, 1, 0.5), (1, 2, 0.5), (2, 1, 1.0)], dtype=VulnerabilityRow_dtype)
        block_1 = np.array([(1, 1, 0.3), (1, 2, 0.7)], dtype=VulnerabilityRow_dtype)
        with open(os.path.join(run_dir, 'vulnerability.bin'), 'wb') as f:
            f.write(np.array([2], dtype='i4').tobytes())  # header: max_damage_bin_idx=2
            f.write(block_2.tobytes())
            f.write(block_1.tobytes())
        np.array([
            (1, 4 + block_2.nbytes, block_1.nbytes, 0),
            (2, 4, block_2.nbytes, 0),
        ], dtype=VulnerabilityIndex_dtype).tofile(os.path.join(run_dir, 'vulnerability.idx'))

        vulnerability_to_parquet(run_dir)

        table = self._read_parquet_vulns(run_dir)
        self.assertEqual(list(table['vulnerability_id']), [1, 2])
        np.testing.assert_allclose(table['vuln_array'][0], [0.3, 0.0, 0.7, 0.0])
        np.testing.assert_allclose(table['vuln_array'][1], [0.5, 1.0, 0.5, 0.0])

    def test_vulnerability_to_parquet_rejects_bad_idx_entries(self):
        """An idx entry outside the bin's data, or off a row boundary, raises a clear error naming
        the entry instead of reading another entry's rows (misaligned) or failing with a bare
        IndexError or zlib error (out of bounds). Nothing is written before the check."""
        from oasislmf.pytools.getmodel.common import VulnerabilityIndex_dtype
        from oasislmf.utils.exceptions import OasisException

        outside = "vulnerability_id 1 references bytes .* outside the vulnerability file's data"
        misaligned = "not aligned to its 12-byte records"

        def offset_past_end(idx, bin_size):
            idx['offset'][0] = bin_size

        def offset_off_row_boundary(idx, bin_size):
            idx['offset'][0] += 1

        def offset_in_header(idx, bin_size):
            idx['offset'][0] = 0

        def size_past_end(idx, bin_size):
            idx['size'][0] = bin_size

        cases = [
            ('offset_past_end', False, offset_past_end, outside),
            ('offset_off_row_boundary', False, offset_off_row_boundary, misaligned),
            ('offset_in_header', False, offset_in_header, outside),
            ('size_past_end', False, size_past_end, outside),
            ('zipped_offset_past_end', True, offset_past_end, outside),
            ('zipped_offset_in_header', True, offset_in_header, outside),
        ]
        for name, zip_files, corrupt, message in cases:
            with self.subTest(name):
                run_dir = os.path.join(self.temp_dir, f'bad_idx_{name}')
                self._write_indexed_vuln_pair(run_dir, zip_files=zip_files)
                bin_path, idx_path = os.path.join(run_dir, 'vulnerability.bin'), os.path.join(run_dir, 'vulnerability.idx')
                idx = np.fromfile(idx_path, dtype=VulnerabilityIndex_dtype)
                corrupt(idx, os.path.getsize(bin_path))
                idx.tofile(idx_path)

                with self.assertRaisesRegex(OasisException, message):
                    vulnerability_to_parquet(run_dir)
                self.assertFalse(os.path.exists(os.path.join(run_dir, 'vulnerability_parquet_meta.json')))
                self.assertFalse(os.path.exists(os.path.join(run_dir, 'vulnerability_dataset.parquet')))

    def test_vulnerability_to_parquet_rejects_truncated_indexed_bin(self):
        """A truncated bin (its last entry now running past the end) raises the same clear error."""
        from oasislmf.utils.exceptions import OasisException

        for zip_files in (False, True):
            with self.subTest(zip_files=zip_files):
                run_dir = os.path.join(self.temp_dir, f'truncated_{zip_files}')
                self._write_indexed_vuln_pair(run_dir, zip_files=zip_files)
                bin_path = os.path.join(run_dir, 'vulnerability.bin')
                with open(bin_path, 'rb') as f:
                    data = f.read()
                with open(bin_path, 'wb') as f:
                    f.write(data[:-1])

                with self.assertRaisesRegex(OasisException, "vulnerability_id 4 references bytes .* outside"):
                    vulnerability_to_parquet(run_dir)

    def test_get_vulns_parquet_from_indexed_pair_matches_bin_idx(self):
        """Round trip: get_vulns on the parquet converted from an indexed pair returns what
        get_vulns returns reading that bin + idx directly."""
        run_dir = os.path.join(self.temp_dir, 'indexed_round_trip')
        self._write_indexed_vuln_pair(run_dir)
        vulnerability_to_parquet(run_dir)

        model_storage = LocalStorage(root_dir=run_dir, cache_dir=None)
        results = {}
        for file_type in ('parquet', 'bin'):
            results[file_type] = get_vulns(model_storage, run_dir, self.vuln_map, self.vuln_map_keys,
                                           self.num_intensity_bins, ignore_file_type={'parquet', 'bin'} - {file_type})

        for vuln_array, vulns_id, num_damage_bins in results.values():
            self.assertEqual(num_damage_bins, self.expected_outputs['num_damage_bins'])
            for vuln_id in vulns_id:
                actual_index = np.where(vulns_id == vuln_id)[0][0]
                np.testing.assert_allclose(vuln_array[actual_index],
                                           self.expected_outputs['vuln_array'][self.vuln_dict_base[vuln_id]])
        np.testing.assert_array_equal(results['parquet'][1], results['bin'][1])
        np.testing.assert_array_equal(results['parquet'][0], results['bin'][0])

    def test_vulnerability_to_parquet_failure_leaves_no_parquet_output(self):
        """get_vulns prefers vulnerability_dataset.parquet over the bin files, so a conversion that
        fails part way must not leave a meta file or dataset folder behind: they would break every
        later run on the model until deleted by hand (#2363)."""
        bad_data = np.array([
            (1, 1, 1, 0.5),
            (1, 1, 4, 0.5),  # damage_bin_id=4 exceeds the header's max_damage_bin_idx=2 below
            (2, 1, 1, 1.0),
        ], dtype=self.mock_vuln_data.dtype)
        run_dir = os.path.join(self.temp_dir, 'failed_conversion')
        os.makedirs(run_dir)
        with open(os.path.join(run_dir, 'vulnerability.bin'), 'wb') as f:
            f.write(np.array([2], dtype='i4').tobytes())  # header: max_damage_bin_idx=2
            f.write(bad_data.tobytes())

        with self.assertRaisesRegex(Exception, "bigger that expected maximum"):
            vulnerability_to_parquet(run_dir)

        self.assertFalse(os.path.exists(os.path.join(run_dir, 'vulnerability_parquet_meta.json')))
        self.assertFalse(os.path.exists(os.path.join(run_dir, 'vulnerability_dataset.parquet')))
        self._assert_no_temp_files(run_dir)

    def _assert_no_temp_files(self, run_dir):
        """vulnerability_to_parquet writes under hidden temporary names; none may be left behind."""
        self.assertEqual([name for name in os.listdir(run_dir) if name.startswith('.')], [])

    def _write_flat_vuln_bin(self, run_dir, data, max_damage_bin_idx):
        with open(os.path.join(run_dir, 'vulnerability.bin'), 'wb') as f:
            f.write(np.array([max_damage_bin_idx], dtype='i4').tobytes())
            f.write(np.array(data, dtype=self.mock_vuln_data.dtype).tobytes())

    def _read_meta(self, run_dir):
        import json
        with open(os.path.join(run_dir, 'vulnerability_parquet_meta.json')) as f:
            return json.load(f)

    def test_vulnerability_to_parquet_failure_keeps_existing_dataset(self):
        """A conversion that fails part way leaves the dataset and meta from an earlier, successful
        conversion exactly as they were, rather than a half-written dataset get_vulns would read."""
        run_dir = os.path.join(self.temp_dir, 'failed_reconversion')
        os.makedirs(run_dir)
        self._write_flat_vuln_bin(run_dir, self.mock_vuln_data, max_damage_bin_idx=3)
        vulnerability_to_parquet(run_dir)
        meta_before = self._read_meta(run_dir)
        table_before = self._read_parquet_vulns(run_dir)

        self._write_flat_vuln_bin(run_dir, [(1, 1, 1, 0.5), (1, 1, 4, 0.5), (2, 1, 1, 1.0)], max_damage_bin_idx=2)
        with self.assertRaisesRegex(Exception, "bigger that expected maximum"):
            vulnerability_to_parquet(run_dir)

        self.assertEqual(self._read_meta(run_dir), meta_before)
        pd.testing.assert_frame_equal(self._read_parquet_vulns(run_dir), table_before)
        self.assertEqual(os.listdir(os.path.join(run_dir, 'vulnerability_dataset.parquet')), ['part_0.parquet'])
        self._assert_no_temp_files(run_dir)

    def test_vulnerability_to_parquet_replaces_existing_dataset(self):
        """A successful conversion replaces the whole earlier dataset, so no part from it survives
        alongside the new parts, and updates the meta file."""
        run_dir = os.path.join(self.temp_dir, 'reconversion')
        os.makedirs(run_dir)
        self._write_flat_vuln_bin(run_dir, self.mock_vuln_data, max_damage_bin_idx=3)
        vulnerability_to_parquet(run_dir)
        dataset_dir = os.path.join(run_dir, 'vulnerability_dataset.parquet')
        shutil.copy(os.path.join(dataset_dir, 'part_0.parquet'), os.path.join(dataset_dir, 'part_7.parquet'))

        self._write_flat_vuln_bin(run_dir, [(1, 1, 1, 0.3), (1, 1, 2, 0.7), (2, 1, 1, 1.0)], max_damage_bin_idx=2)
        vulnerability_to_parquet(run_dir)

        self.assertEqual(os.listdir(dataset_dir), ['part_0.parquet'])
        self.assertEqual(self._read_meta(run_dir), {'num_vulnerability_id': 2, 'num_intensity_bins': 1, 'num_damage_bins': 2})
        table = self._read_parquet_vulns(run_dir)
        self.assertEqual(list(table['vulnerability_id']), [1, 2])
        np.testing.assert_allclose(table['vuln_array'][0], [0.3, 0.7])
        np.testing.assert_allclose(table['vuln_array'][1], [1.0, 0.0])
        self._assert_no_temp_files(run_dir)

    def test_vulnerability_to_parquet_writes_through_symlinks(self):
        """set_vulnerability_set links vulnerability_dataset.parquet and the meta file to a named
        vulnerability set. Converting replaces the linked set, and keeps the links."""
        run_dir = os.path.join(self.temp_dir, 'symlinked')
        os.makedirs(run_dir)
        set_dir = os.path.join(run_dir, 'vulnerability_dataset_1.parquet')
        set_meta = os.path.join(run_dir, 'vulnerability_parquet_meta_1.json')
        os.makedirs(set_dir)
        with open(os.path.join(set_dir, 'part_3.parquet'), 'w') as f:
            f.write('stale')
        with open(set_meta, 'w') as f:
            f.write('{}')
        dataset_link = os.path.join(run_dir, 'vulnerability_dataset.parquet')
        meta_link = os.path.join(run_dir, 'vulnerability_parquet_meta.json')
        try:
            os.symlink(set_dir, dataset_link)
            os.symlink(set_meta, meta_link)
        except OSError as e:
            self.skipTest(f"symlinks not available: {e}")
        self._write_flat_vuln_bin(run_dir, self.mock_vuln_data, max_damage_bin_idx=3)

        vulnerability_to_parquet(run_dir)

        self.assertTrue(os.path.islink(dataset_link))
        self.assertTrue(os.path.islink(meta_link))
        self.assertEqual(os.listdir(set_dir), ['part_0.parquet'])
        self.assertEqual(self._read_meta(run_dir)['num_vulnerability_id'], 4)
        self.assertEqual(list(self._read_parquet_vulns(run_dir)['vulnerability_id']), [1, 2, 3, 4])
        self._assert_no_temp_files(run_dir)

    def tearDown(self):
        # numba leaks the arguments of a jitted function when an exception propagates into it from a jitted callee
        # (numba/numba#10803), so the error tests leave vulnerability.bin mapped and Windows can't delete it (#2238)
        shutil.rmtree(self.temp_dir, ignore_errors=True)


class GetModelTests(TestCase):
    """
    This class can be used to test the get model functions in a testing environment. Running this is an effective way
    for isolated development. Patches and mocks can be used to speed up the development however, the get model is
    functional so mocking is not essential. The functions below are commented out as they will automatically run in
    an continuous integration. However, they can be uncommented and used for debugging and development. The example
    data in this directory has the following config:

    {
        "num_vulnerabilities": 50,
        "num_intensity_bins": 50,
        "num_damage_bins": 50,
        "vulnerability_sparseness": 0.5,
        "num_events": 500,
        "num_areaperils": 100,
        "areaperils_per_event": 100,
        "intensity_sparseness": 0.5,
        "num_periods": 1000,
        "num_locations": 1000,
        "coverages_per_location": 3,
        "num_layers": 1
    }

    The data was generated using the oasislmf-get-model-testing repo and has the following formats:

    CSV => all files
    bin => all files
    parquet => vulnerability only
    """
    pass
    # def test_outcome(self):
    #     from multiprocessing.shared_memory import SharedMemory

    # def test_convert_footprint_to_parquet(self):
    #     from oasislmf.pytools.getmodel.footprint import Footprint
    #     from contextlib import ExitStack
    #     import json
    #     import numpy as np
    #     import pandas as pd
    #
    #     static_path: str = "./conversions/"
    #
    #     with ExitStack() as stack:
    #         footprint_obj = stack.enter_context(Footprint.load(static_path=static_path,
    #                                                            ignore_file_type={
    #                                                                'footprint.bin.z',
    #                                                                'footprint.idx.z'
    #                                                                }
    #                                                            )
    #                                             )
    #         # areaperil_id, intensity_bin_id, probability
    #
    #         buffer = []
    #
    #         for key in footprint_obj.footprint_index.keys():
    #             buffer.append(footprint_obj.get_event(key))
    #
    #         data = np.concatenate(buffer)
    #
    #         meta_data = {
    #             "num_intensity_bins": footprint_obj.num_intensity_bins,
    #             "has_intensity_uncertainty": True if footprint_obj.has_intensity_uncertainty is 1 else False
    #         }
    #         print(meta_data)
    #         print(data[0])
    #         df = pd.DataFrame(data)
    #         print(df.head())
    #
    # with open(f'{static_path}/footprint_parquet_meta.json', 'w') as outfile:
    #     json.dump(meta_data, outfile)

    # def test_load_parquet(self):
    #     vulns_dict = get_items(input_path="./")[0]
    #     parquet_handle = pq.ParquetDataset("./vulnerability_dataset/part_0.parquet",
    #                                        use_legacy_dataset=False,
    #                                        filters=[("vulnerability_id", "in", list(vulns_dict))],
    #                                        memory_map=True)
    #     vuln_table = parquet_handle.read()
    #     vuln_meta = vuln_table.schema.metadata
    #     num_damage_bins = int(vuln_meta[b"num_damage_bins"].decode("utf-8"))
    #     number_of_intensity_bins = int(vuln_meta[b"num_intensity_bins"].decode("utf-8"))
    #     vuln_array = np.vstack(vuln_table['vuln_array'].to_numpy()).reshape(vuln_table['vuln_array'].length(),
    #                                                                         num_damage_bins,
    #                                                                         number_of_intensity_bins)
    #     vulns_id = vuln_table['vulnerability_id'].to_numpy()
    #
    #     parquet_handle_two = pq.ParquetDataset("./vulnerability_dataset/part_0.parquet",
    #                                        use_legacy_dataset=False,
    #                                        filters=[("vulnerability_id", "in", list(vulns_dict))],
    #                                        memory_map=True)
    #     vuln_table_two = parquet_handle.read()
    #     vuln_meta_two = vuln_table_two.schema.metadata
    #     num_damage_bins_two = int(vuln_meta[b"num_damage_bins"].decode("utf-8"))
    #     number_of_intensity_bins_two = int(vuln_meta[b"num_intensity_bins"].decode("utf-8"))
    #     vuln_array_two = np.vstack(vuln_table_two['vuln_array'].to_numpy()).reshape(vuln_table_two['vuln_array'].length(),
    #                                                                         num_damage_bins_two,
    #                                                                         number_of_intensity_bins_two)
    #     vulns_id_two = vuln_table['vulnerability_id'].to_numpy()
    #     print(id(vuln_table))
    #     print(id(vuln_table_two))

    # def test_load_footprint(self):
    #     from oasislmf.pytools.getmodel.footprint import Footprint
    #     import pandas as pd
    #     import pyarrow as pa
    #     import pyarrow.parquet as pq
    #
    #     with Footprint.load(static_path="./conversions/") as test:
    #         outcome = test
    #         print(outcome)
    # print("here is the outcome: ", outcome.footprint_index)

    # buffer = []
    #
    # for key in outcome.footprint_index.keys():
    #     row = outcome.footprint_index[key]
    #     row["event_id"] = key
    #     buffer.append(row)
    # df = pd.DataFrame(buffer)
    # print(df.head())
    # table = pa.Table.from_pandas(df)
    # pq.write_table(table, "./footprint.parquet")

    # print(outcome.footprint_index.head())

    # def test_update(self):
    #     vulns_dict = get_items(input_path="./", file_type="bin")[0]
    #     second_outcome = get_vulns(static_path="./static/", vuln_dict=vulns_dict, num_intensity_bins=50,
    #                                file_type="parquet")

    # def test_get_vulns(self):
    #     vulns_dict = get_items(input_path="./")[0]
    #     first_outcome = get_vulns(static_path="./static/", vuln_dict=vulns_dict, num_intensity_bins=50,
    #                               ignore_file_type={"parquet"})
    #     vulnerability_array = first_outcome[0]
    #
    #     second_outcome = get_vulns(static_path="./static/", vuln_dict=vulns_dict, num_intensity_bins=50)
    #     second_vulnerability_array = second_outcome[0]
    #     print()
    #     print(second_vulnerability_array)
    #     print(vulnerability_array)


if __name__ == "__main__":
    main()
