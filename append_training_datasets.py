import pyarrow.parquet as pq
import pyarrow as pa

input_files = [
    "/data/rushi/predictions_graph/screening_results.parquet",
    "/data/rushi/predictions_graph/screening_results_3.parquet",
    "/data/rushi/predictions_graph/screening_results_4.parquet"
]

def concatenate_parquets(data_list:list,out_dir:str):
    """_summary_

    Args:
        data_list (list): _description_
        out_dir (str): _description_
    """
    
    
    
    
output_file = "/data/rushi/predictions_graph/GNN_screening_results_final.parquet"

writer = None

for file in input_files:
    parquet_file = pq.ParquetFile(file)

    for i in range(parquet_file.num_row_groups):
        table = parquet_file.read_row_group(i)

        if writer is None:
            writer = pq.ParquetWriter(
                output_file,
                table.schema,
                compression="snappy"
            )

        writer.write_table(table)

writer.close()