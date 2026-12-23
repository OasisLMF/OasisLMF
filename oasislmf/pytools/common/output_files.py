from oasislmf.pytools.common.parquet import BufferedParquetWriter


def open_output_files(outmap, stack, output_binary, output_parquet, noheader):
    """Open each output file to compute, writing the csv header unless noheader is set

    Args:
        outmap (dict): Output types, each with "compute", "file_path", "headers" and "dtype".
            The open file is stored in its "file" entry.
        stack (contextlib.ExitStack): Stack that closes the files.
        output_binary (bool): Open the files for binary output.
        output_parquet (bool): Open the files for parquet output.
        noheader (bool): Skip the csv header.
    """
    for out_type in outmap.values():
        if not out_type["compute"]:
            continue
        if output_binary:
            out_type["file"] = stack.enter_context(open(out_type["file_path"], 'wb'))
        elif output_parquet:
            out_type["file"] = stack.enter_context(BufferedParquetWriter(out_type["file_path"], out_type["dtype"]))
        else:
            out_type["file"] = stack.enter_context(open(out_type["file_path"], 'w'))
            if not noheader:
                out_type["file"].write(','.join(out_type["headers"]) + '\n')
