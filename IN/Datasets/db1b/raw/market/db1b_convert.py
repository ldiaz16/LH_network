import duckdb

zip_path = "Origin_and_Destination_Survey_DB1BMarket_2024_2.zip"
inner = "Origin_and_Destination_Survey_DB1BMarket_2024_2.csv"

con = duckdb.connect()

con.execute(f"""
COPY (
    SELECT
        ORIGIN,
        DEST,
        ORIGIN_STATE_ABR,
        DEST_STATE_ABR,
        PASSENGERS,
        FARE,
        MILES,
        YEAR,
        QUARTER
    FROM read_csv(
        'zip://{zip_path}!{inner}',
        delim=',',
        quote='"',
        escape='"',
        header=true,
        ignore_errors=true,
        null_padding=true,
        strict_mode=false,
        max_line_size=10000000
    )
    WHERE ORIGIN_STATE_ABR = 'NY' OR DEST_STATE_ABR = 'NY'
) TO 'db1b_market_2024_q2_ny.parquet'
(FORMAT PARQUET);
""")

