"""This script is to get the top hits for the predictions made by all the methods
This requires duckdb library"""

import time 
import os 
import sys
from glob import glob
import argparse

import duckdb
con = duckdb.connect()

def get_hits(file_paths: list, iteration: int, save_dir: str):
    """
    :params file_paths: list of paths to prediction files stored in .parquet format
    :params iteration: for which iteration we are processing predictions
    :params save_dir: directory to save the results
    """

    save_path = f"{save_dir}/iteration_{iteration}_shortlist.csv"

    # Create table using first file
    first_file = file_paths[0]

    if iteration == 1:
        con.execute(f"""
            CREATE TABLE final_shortlist AS
            SELECT *
            FROM read_parquet('{first_file}')
            WHERE predicted_score <= (
                SELECT quantile_cont(predicted_score, 0.05)
                FROM read_parquet('{first_file}')
            )
            AND prediction_deviation >= (
                SELECT quantile_cont(prediction_deviation, 0.99)
                FROM read_parquet('{first_file}')
            )
        """)

    elif iteration == 2:
        con.execute(f"""
            CREATE TABLE final_shortlist AS
            SELECT *
            FROM read_parquet('{first_file}')
            WHERE predicted_score <= (
                SELECT quantile_cont(predicted_score, 0.05)
                FROM read_parquet('{first_file}')
            )
        """)
    else:
        raise ValueError("Invalid iteration! provide any from [1,2]")

    # Insert remaining files
    for f in file_paths[1:]:

        if iteration == 1:
            con.execute(f"""
                INSERT INTO final_shortlist
                SELECT *
                FROM read_parquet('{f}')
                WHERE predicted_score <= (
                    SELECT quantile_cont(predicted_score, 0.05)
                    FROM read_parquet('{f}')
                )
                AND prediction_deviation >= (
                    SELECT quantile_cont(prediction_deviation, 0.99)
                    FROM read_parquet('{f}')
                )
            """)
        else:  # iteration == 2
            con.execute(f"""
                INSERT INTO final_shortlist
                SELECT *
                FROM read_parquet('{f}')
                WHERE predicted_score <= (
                    SELECT quantile_cont(predicted_score, 0.05)
                    FROM read_parquet('{f}')
                )
            """)

    # # save output
    # con.execute(f"""
    #     COPY final_shortlist
    #     TO '{save_path}'
    #     (HEADER, DELIMITER ',')
    # """)
    
    # # save output withDescending order of prediction_deviation
        
    if iteration == 1:
        # # save table according to the ascending order of predicted
        con.execute(f"""
                    COPY (
                    SELECT *
                    FROM (
                    SELECT *,
                    ROW_NUMBER() OVER (
                    PARTITION BY compound_id
                    ORDER BY prediction_deviation DESC
                    ) AS rn
                    FROM final_shortlist
                    )
                    WHERE rn = 1
                    ORDER BY prediction_deviation DESC
                    )
                    TO '{save_path}'
                    (HEADER, DELIMITER ',')
                    """)
    else:
        con.execute(f"""
                    COPY (
                    SELECT *
                    FROM final_shortlist
                    ORDER BY predicted_score ASC   -- or DESC
                    )
                    TO '{save_path}'
                    (HEADER, DELIMITER ',')
                    """)

    print(f"Predictions saved at: {save_path}")

if __name__=="__main__":
    
    #getting the inputs
    parser = argparse.ArgumentParser(
    description="gives the shortlisted molecules by getting top 5 percent predicted docking score")
    
    parser.add_argument("--project", required=True,
    help="A project name under which all outputs will be saved (Always remember)")
    
    parser.add_argument("--iteration", type=int, default=1,choices=[1, 2],
    help="Number of iteration for the active learning (must be 1 or 2)")
    
    args = parser.parse_args()
    
    # getting project dir
    PROJECT_DIR = f"./data/{str(args.project)}/iteration_{str(args.iteration)}"
    os.makedirs(PROJECT_DIR, exist_ok=True)
    
    # making save dir
    SAVE_DIR = f"{PROJECT_DIR}/predictions"
    os.makedirs(SAVE_DIR, exist_ok=True)
    
    # getting the method wise prediction files
    file_paths = glob(f"{PROJECT_DIR}/*predictions.parquet")
    if len(file_paths) == 0:
        raise FileExistsError(f"No prediction files found at: {PROJECT_DIR}")
    else:
        print(f"Analyzing {len(file_paths)} prediction files")
        print(file_paths)
    # sys.exit()
    st = time.time()
    get_hits(
        file_paths=file_paths,
        iteration=args.iteration,
        save_dir=SAVE_DIR
    )
    elapsed = time.time() - st
    print(f"\nTime required to get hits for iteration {args.iteration}: {time.strftime('%H:%M:%S', time.gmtime(elapsed))}")