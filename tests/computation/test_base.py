import json
import logging
import os

import pytest

from oasislmf.computation.base import ComputationStep
from oasislmf.utils.log_config import OasisLogConfig


class DummyComputationStep(ComputationStep):
    """Minimal concrete ComputationStep used to exercise _apply_log_config()."""

    def run(self):
        pass


@pytest.fixture
def oasis_loggers():
    """Give each test a clean 'oasislmf'/'ods_tools' logger state to assert against,
    and restore whatever was there before once the test is done so other tests /
    modules relying on global logger state aren't affected.
    """
    logger = logging.getLogger('oasislmf')
    ods_logger = logging.getLogger('ods_tools')

    orig_level = logger.level
    orig_ods_level = ods_logger.level
    orig_handlers = list(logger.handlers)

    for h in orig_handlers:
        logger.removeHandler(h)

    handler = logging.StreamHandler()
    handler.name = 'oasislmf'
    handler.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(handler)
    logger.setLevel(logging.WARNING)
    ods_logger.setLevel(logging.WARNING)

    yield logger, ods_logger, handler

    logger.removeHandler(handler)
    for h in orig_handlers:
        logger.addHandler(h)
    logger.setLevel(orig_level)
    ods_logger.setLevel(orig_ods_level)


def test_no_log_kwargs__logger_untouched(oasis_loggers):
    logger, ods_logger, handler = oasis_loggers

    DummyComputationStep()

    assert logger.level == logging.WARNING
    assert ods_logger.level == logging.WARNING
    assert handler.formatter._fmt == '%(message)s'


def test_verbose_only__logger_untouched(oasis_loggers):
    """verbose must never influence the logger here - that's setup_logger()'s job,
    and it has context (the nested MDK 'logging' config block) this class doesn't."""
    logger, ods_logger, handler = oasis_loggers

    DummyComputationStep(verbose=True)

    assert logger.level == logging.WARNING
    assert ods_logger.level == logging.WARNING
    assert handler.formatter._fmt == '%(message)s'


def test_log_level_set__applied_to_logger_and_ods_tools(oasis_loggers):
    logger, ods_logger, handler = oasis_loggers

    DummyComputationStep(log_level='DEBUG')

    assert logger.level == logging.DEBUG
    # DEBUG on the main logger also raises ods_tools to DEBUG (see get_ods_tools_level)
    assert ods_logger.level == logging.DEBUG


def test_log_level_set_non_debug__ods_tools_stays_warning(oasis_loggers):
    logger, ods_logger, handler = oasis_loggers

    DummyComputationStep(log_level='ERROR')

    assert logger.level == logging.ERROR
    assert ods_logger.level == logging.WARNING


def test_log_format_set__formatter_applied_to_all_handlers(oasis_loggers):
    logger, ods_logger, handler = oasis_loggers

    DummyComputationStep(log_format='compact')

    expected_fmt = OasisLogConfig.FORMAT_TEMPLATES['compact']
    assert handler.formatter._fmt == expected_fmt
    # log_format alone must not touch the level
    assert logger.level == logging.WARNING


def test_log_level_and_log_format_set_together(oasis_loggers):
    logger, ods_logger, handler = oasis_loggers

    DummyComputationStep(log_level='DEBUG', log_format='simple')

    assert logger.level == logging.DEBUG
    assert ods_logger.level == logging.DEBUG
    assert handler.formatter._fmt == OasisLogConfig.FORMAT_TEMPLATES['simple']


def test_verbose_does_not_override_explicit_log_level(oasis_loggers):
    """Regression test: verbose must not be folded into the level computation
    alongside an explicit log_level - the explicit value always wins outright."""
    logger, ods_logger, handler = oasis_loggers

    DummyComputationStep(verbose=True, log_level='ERROR')

    assert logger.level == logging.ERROR


def test_global_params_choices_and_no_cli_flag():
    """log_level/log_format/verbose should be collectable step params with the right
    choices, so they show up correctly in the generated computation settings schema,
    but must not be exposed as their own CLI flag (no 'help' key) since those are
    already registered directly by OasisBaseCommand."""
    params = {p['name']: p for p in DummyComputationStep.get_params()}

    assert params['log_level']['choices'] == OasisLogConfig.STANDARD_LEVELS
    assert params['log_format']['choices'] == list(OasisLogConfig.FORMAT_TEMPLATES.keys())
    assert params['verbose']['default'] is False

    for name in ('verbose', 'log_level', 'log_format'):
        assert 'help' not in params[name]


def test_mdk_config_logging_block_honoured_when_log_level_reapplied(oasis_loggers, tmp_path):
    """ods_tools_level from the MDK config file's "logging" block must still be applied
    when the level is re-applied from computation settings."""
    logger, ods_logger, handler = oasis_loggers
    config_fp = tmp_path / 'oasislmf.json'
    config_fp.write_text(json.dumps({'logging': {'ods_tools_level': 'ERROR'}}))

    DummyComputationStep(log_level='DEBUG', config=str(config_fp))

    assert logger.level == logging.DEBUG
    assert ods_logger.level == logging.ERROR


@pytest.mark.parametrize('config_content', [None, '{not valid json'])
def test_unreadable_mdk_config__warns_and_falls_back_to_defaults(oasis_loggers, tmp_path, caplog, config_content):
    logger, ods_logger, handler = oasis_loggers
    config_fp = tmp_path / 'oasislmf.json'
    if config_content is not None:
        config_fp.write_text(config_content)

    with caplog.at_level(logging.WARNING, logger='oasislmf.computation.base'):
        DummyComputationStep(log_level='DEBUG', config=str(config_fp))

    assert f"Could not re-load MDK config file for logging: {config_fp}" in caplog.text
    assert logger.level == logging.DEBUG
    assert ods_logger.level == logging.DEBUG


def test_log_format_set__other_handlers_untouched(oasis_loggers):
    logger, ods_logger, handler = oasis_loggers
    other_handler = logging.StreamHandler()
    other_handler.name = 'other'
    other_handler.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(other_handler)
    try:
        DummyComputationStep(log_format='compact')
    finally:
        logger.removeHandler(other_handler)

    assert handler.formatter._fmt == OasisLogConfig.FORMAT_TEMPLATES['compact']
    assert other_handler.formatter._fmt == '%(message)s'


def test_get_default_run_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    DummyComputationStep.run_dir_key = 'dummy'
    try:
        run_dir = DummyComputationStep.get_default_run_dir()
    finally:
        del DummyComputationStep.run_dir_key

    assert os.path.dirname(run_dir) == os.path.join(str(tmp_path), 'runs')
    assert os.path.basename(run_dir).startswith('dummy-')


class DummySchemaStep(DummyComputationStep):
    step_params = [
        {'name': 'some_flag', 'default': False, 'help': 'A boolean flag'},
        {'name': 'some_choice', 'choices': ['a', 'b']},
        {'name': 'some_count', 'type': int},
        {'name': 'some_ratio', 'type': float},
        {'name': 'some_settings_json', 'is_path': True},
    ]
    settings_params = [{'name': 'some_settings_json', 'loader': json.load}]


def test_computation_settings_json_schema():
    """Global logging params appear in the schema, but 'config' (exclude_from_schema)
    and settings files (settings_params) must not."""
    properties = DummySchemaStep.get_computation_settings_json_schema()['properties']

    assert 'config' not in properties
    assert 'some_settings_json' not in properties
    assert properties['log_level']['enum'] == OasisLogConfig.STANDARD_LEVELS
    assert properties['log_format']['enum'] == list(OasisLogConfig.FORMAT_TEMPLATES.keys())
    assert properties['verbose'] == {'type': 'boolean'}
    assert properties['some_flag'] == {'type': 'boolean', 'description': 'A boolean flag'}
    assert properties['some_choice'] == {'type': 'string', 'enum': ['a', 'b']}
    assert properties['some_count'] == {'type': 'integer'}
    assert properties['some_ratio'] == {'type': 'number'}


def _load_json(fp):
    with open(fp) as f:
        return json.load(f)


class DummyRoleStep(DummyComputationStep):
    step_params = [
        {'name': 'num_processes', 'type': int, 'default': 2},
        {'name': 'mode', 'default': 'fast'},
        {'name': 'analysis_settings_json', 'is_path': True},
    ]
    settings_params = [{'name': 'analysis_settings_json', 'loader': _load_json, 'user_role': 'user'}]


@pytest.fixture
def analysis_settings(tmp_path):
    fp = tmp_path / 'analysis_settings.json'
    fp.write_text(json.dumps({'computation_settings': {'num_processes': 8, 'mode': 'slow'}}))
    return str(fp)


def test_computation_settings_role__default__settings_override_everything(analysis_settings, monkeypatch):
    """Without computation_settings_role, computation_settings still override explicit arguments
    (admin, as before #1819)."""
    monkeypatch.delenv('OASIS_ENV_OVERRIDE', raising=False)
    args = DummyRoleStep.get_arguments(analysis_settings_json=analysis_settings, num_processes=4)
    assert args['num_processes'] == 8
    assert args['mode'] == 'slow'
    assert args['computation_settings_role'] is None


def test_computation_settings_role__admin__same_as_default(analysis_settings):
    args = DummyRoleStep.get_arguments(analysis_settings_json=analysis_settings, num_processes=4,
                                       computation_settings_role='admin')
    assert (args['num_processes'], args['mode']) == (8, 'slow')


def test_computation_settings_role__user__cannot_override_explicit_value(analysis_settings, caplog):
    with caplog.at_level(logging.WARNING, logger='oasislmf'):
        args = DummyRoleStep.get_arguments(analysis_settings_json=analysis_settings, num_processes=4,
                                           computation_settings_role='user')
    assert args['num_processes'] == 4
    assert "'num_processes': 8 ignored" in caplog.text
    assert 'mode' not in caplog.text


def test_computation_settings_role__user__can_change_defaults(analysis_settings):
    """Defaults, and arguments passed as None (unset), can still be changed by a 'user'."""
    args = DummyRoleStep.get_arguments(analysis_settings_json=analysis_settings, mode=None,
                                       computation_settings_role='user')
    assert (args['num_processes'], args['mode']) == (8, 'slow')


def test_computation_settings_role__user__env_override_is_explicit(analysis_settings, monkeypatch):
    monkeypatch.setenv('OASIS_ENV_OVERRIDE', 'true')
    monkeypatch.setenv('OASIS_NUM_PROCESSES', '3')
    args = DummyRoleStep.get_arguments(analysis_settings_json=analysis_settings, computation_settings_role='user')
    assert (args['num_processes'], args['mode']) == (3, 'slow')


def test_computation_settings_role__user__cannot_set_caller_only_params(tmp_path):
    """'config' and the role itself are chosen by the caller, never by computation_settings."""
    fp = tmp_path / 'analysis_settings.json'
    fp.write_text(json.dumps({'computation_settings': {'config': 'other.json', 'computation_settings_role': 'admin',
                                                       'num_processes': 8}}))
    args = DummyRoleStep.get_arguments(analysis_settings_json=str(fp), num_processes=4, computation_settings_role='user')
    assert args['config'] is None
    assert args['computation_settings_role'] == 'user'
    assert args['num_processes'] == 4


def test_computation_settings_role__in_cli_but_not_in_schema():
    params = {p['name']: p for p in DummyRoleStep.get_params()}
    assert params['computation_settings_role']['choices'] == ['admin', 'user']
    assert params['computation_settings_role']['default'] is None
    assert 'help' in params['computation_settings_role']
    assert 'computation_settings_role' not in DummyRoleStep.get_computation_settings_json_schema()['properties']


class DummyCodeStep(DummyRoleStep):
    step_params = DummyRoleStep.step_params + [
        {'name': 'post_analysis_module', 'is_path': True, 'pre_exist': False},
        {'name': 'post_analysis_class_name', 'admin_only': True, 'default': 'PostAnalysis'},
    ]


@pytest.fixture
def code_settings(tmp_path):
    fp = tmp_path / 'analysis_settings.json'
    fp.write_text(json.dumps({'computation_settings': {
        'post_analysis_module': '/tmp/evil.py', 'post_analysis_class_name': 'Evil', 'mode': 'slow'}}))
    return str(fp)


def test_computation_settings_role__user__cannot_set_admin_only_params(code_settings, caplog):
    """Paths and code-choosing params stay as the caller left them under 'user', even when unset (None)
    or at their default; other defaults can still be changed."""
    with caplog.at_level(logging.WARNING, logger='oasislmf'):
        args = DummyCodeStep.get_arguments(analysis_settings_json=code_settings, post_analysis_module=None,
                                           computation_settings_role='user')
    assert args['post_analysis_module'] is None
    assert args['post_analysis_class_name'] == 'PostAnalysis'
    assert args['mode'] == 'slow'
    assert "'post_analysis_module': '/tmp/evil.py' ignored" in caplog.text


def test_computation_settings_role__admin__can_set_admin_only_params(code_settings):
    args = DummyCodeStep.get_arguments(analysis_settings_json=code_settings, computation_settings_role='admin')
    assert (args['post_analysis_module'], args['post_analysis_class_name']) == ('/tmp/evil.py', 'Evil')


def test_computation_settings_role__admin_only_params_stay_in_schema():
    """Admins can still set them from computation_settings, so they remain in the schema."""
    properties = DummyCodeStep.get_computation_settings_json_schema()['properties']
    assert {'post_analysis_module', 'post_analysis_class_name'} <= set(properties)


@pytest.mark.parametrize('name', [
    'post_analysis_module', 'post_analysis_class_name', 'pre_loss_module', 'exposure_pre_analysis_module',
    'post_file_gen_module', 'lookup_module_path', 'model_custom_gulcalc', 'model_run_dir', 'model_data_dir',
    'oasis_files_dir', 'user_data_dir', 'script_fp', 'oasis_files_prefixes',
])
def test_oasis_manager_code_and_path_params_are_admin_only(name):
    """Every declaration counts, as get_params keeps the first one found for a name."""
    import importlib
    import pkgutil
    import oasislmf.computation
    from oasislmf.computation.base import is_admin_only
    for module in pkgutil.walk_packages(oasislmf.computation.__path__, 'oasislmf.computation.'):
        importlib.import_module(module.name)

    def all_steps(cls):
        for sub in cls.__subclasses__():
            yield sub
            yield from all_steps(sub)

    declarations = [p for step in all_steps(ComputationStep) if step.__module__.startswith('oasislmf.')
                    for p in step.step_params if p['name'] == name]
    assert declarations
    assert all(is_admin_only(p) for p in declarations)


@pytest.mark.parametrize('role, expect_applied', [('user', False), ('admin', True)])
def test_oasis_manager_run_model_code_and_paths_follow_role(tmp_path, role, expect_applied):
    """The case from the #2345 review: under 'user', computation_settings cannot pick the code that runs or
    where it writes, but can still change ordinary defaults; 'admin' still can."""
    from oasislmf.manager import OasisManager
    fp = tmp_path / 'analysis_settings.json'
    fp.write_text(json.dumps({
        'model_supplier_id': 'supplier', 'model_name_id': 'model', 'model_settings': {}, 'number_of_samples': 1,
        'gul_output': True, 'gul_summaries': [{'id': 1, 'ord_output': {'elt_sample': True}}],
        'computation_settings': {'post_analysis_module': '/tmp/evil.py', 'model_run_dir': '/etc/oops',
                                 'model_custom_gulcalc': 'evil', 'num_processes': 3}}))
    args = OasisManager()._params_run_model(analysis_settings_json=str(fp), post_analysis_module=None,
                                            computation_settings_role=role)
    applied = {k: args.get(k) for k in ('post_analysis_module', 'model_run_dir', 'model_custom_gulcalc')}
    if expect_applied:
        assert applied == {'post_analysis_module': '/tmp/evil.py', 'model_run_dir': '/etc/oops', 'model_custom_gulcalc': 'evil'}
    else:
        assert applied == {'post_analysis_module': None, 'model_run_dir': None, 'model_custom_gulcalc': None}
    assert args['num_processes'] == 3
