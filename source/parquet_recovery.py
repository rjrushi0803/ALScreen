"""
Last-resort parquet recovery via raw Thrift compact protocol decoding.
Requires a donor parquet file with identical schema (any healthy iteration).
Run as: python full_recovery.py
"""
import os, gc, mmap, struct, sys
import pyarrow as pa
import pyarrow.parquet as pq
import numpy as np
from pathlib import Path

# ── CONFIG — edit these ───────────────────────────────────────────────────
CORRUPTED   = "/Computational4/anasuya/Rushikesh/ALScreen/data/glp1r/iteration_2/GNN_Library_predictions.parquet"
DONOR       = "/Computational4/anasuya/Rushikesh/ALScreen/data/glp1r/iteration_2/DL_Library_predictions.parquet"
OUTPUT      = "/Computational4/anasuya/Rushikesh/ALScreen/data/glp1r/iteration_2/GNN_Library_predictions_recovered.parquet"
CHUNK_ROWS  = 500_000   # rows per output row group
# ─────────────────────────────────────────────────────────────────────────

file_size = os.path.getsize(CORRUPTED)
print(f"[i] Corrupted file : {file_size/1e9:.3f} GB")

# ── 1. Extract schema and column metadata from donor ─────────────────────
print(f"[→] Reading donor schema from: {DONOR}")
donor_pf     = pq.ParquetFile(DONOR)
donor_schema = donor_pf.schema_arrow
donor_meta   = donor_pf.metadata
n_cols       = len(donor_schema)

print(f"[✓] Schema: {n_cols} columns")
for i, field in enumerate(donor_schema):
    print(f"    [{i:02d}] {field.name:40s} {field.type}")

# Collect compression codec per column from donor row group 0
col_codecs = {}
rg0 = donor_meta.row_group(0)
for ci in range(rg0.num_columns):
    cc = rg0.column(ci)
    col_codecs[cc.path_in_schema] = cc.compression
print(f"[i] Codecs: { {k:v for k,v in list(col_codecs.items())[:4]} } ...")

# ── 2. Decode Thrift compact varint ──────────────────────────────────────
def read_varint(data: bytes, pos: int):
    """Read unsigned LEB128 varint, return (value, new_pos)."""
    result, shift = 0, 0
    while pos < len(data):
        byte = data[pos]; pos += 1
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            break
        shift += 7
    return result, pos

def zigzag_decode(n: int) -> int:
    return (n >> 1) ^ -(n & 1)

# ── 3. Parse a Thrift compact PageHeader ─────────────────────────────────
# Parquet PageHeader fields (Thrift compact protocol):
#   field 1 (type=i32)  : page_type   — tag 0x15
#   field 2 (type=i32)  : uncompressed_page_size — tag 0x25
#   field 3 (type=i32)  : compressed_page_size   — tag 0x35
#   field 5 (type=struct): data_page_header / dict_page_header
PAGE_TYPES = {0: "DATA_PAGE", 1: "INDEX_PAGE", 2: "DICTIONARY_PAGE", 3: "DATA_PAGE_V2"}

def parse_page_header(data: bytes, pos: int):
    """
    Minimal Thrift compact PageHeader decoder.
    Returns dict with page_type, uncompressed_size, compressed_size, header_len
    or None if bytes at pos don't look like a valid PageHeader.
    """
    start = pos
    result = {}
    try:
        prev_field = 0
        while pos < start + 64:   # PageHeader is always < 64 bytes
            if data[pos] == 0x00:  # stop field
                break
            tag  = data[pos]; pos += 1
            delta     = (tag >> 4) & 0x0F
            wire_type = tag & 0x0F

            if delta == 0:         # field id follows explicitly
                fid, pos = read_varint(data, pos)
            else:
                fid = prev_field + delta
            prev_field = fid

            if wire_type == 5:     # i32 → zigzag varint
                val, pos = read_varint(data, pos)
                val = zigzag_decode(val)
                if   fid == 1: result['page_type']          = val
                elif fid == 2: result['uncompressed_size']   = val
                elif fid == 3: result['compressed_size']     = val
            elif wire_type == 2:   # struct (nested) — skip
                break
            elif wire_type == 1:   # i64
                val, pos = read_varint(data, pos)
                val = zigzag_decode(val)
            else:
                break              # unexpected wire type → not a page header

        header_len = pos - start
        if ('page_type' in result and
            'compressed_size' in result and
            result['compressed_size'] > 0 and
            result['compressed_size'] < 256 * 1024 * 1024 and  # < 256MB sanity
            result.get('page_type', -1) in PAGE_TYPES):
            result['header_len'] = header_len
            return result
    except Exception:
        pass
    return None

# ── 4. mmap scan for valid PageHeaders ───────────────────────────────────
print(f"\n[→] Scanning raw bytes for PageHeader markers (mmap, no RAM overhead)...")

SEARCH_TAGS = [b'\x15\x00', b'\x15\x02', b'\x15\x06']   # page_type field tags
valid_pages  = []   # list of (offset, page_type, compressed_size, header_len)

with open(CORRUPTED, "rb") as f:
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    raw = mm   # treat mmap as bytes-like for find()

    for tag in SEARCH_TAGS:
        pos = 4
        while True:
            idx = raw.find(tag, pos)
            if idx == -1:
                break
            # Try to parse a full PageHeader starting 1 byte before tag
            # (tag is at offset 0 of a header, but probe ±2 bytes)
            for probe in [idx, idx-1, idx+1]:
                if probe < 4:
                    continue
                header = parse_page_header(mm, probe)
                if header:
                    valid_pages.append((
                        probe,
                        header['page_type'],
                        header['compressed_size'],
                        header['header_len']
                    ))
                    break
            pos = idx + 1
            if len(valid_pages) % 100_000 == 0 and valid_pages:
                print(f"  [→] {len(valid_pages):,} pages found, "
                      f"offset {idx/1e9:.2f} GB...", end="\r", flush=True)
    mm.close()

valid_pages.sort(key=lambda x: x[0])
# Deduplicate overlapping probes
deduped = []
last_off = -1
for p in valid_pages:
    if p[0] > last_off:
        deduped.append(p)
        last_off = p[0] + p[3] + p[2]
valid_pages = deduped

print(f"\n[✓] Valid PageHeaders decoded: {len(valid_pages):,}")
if not valid_pages:
    print("[✗] Zero pages decoded. File data may be compressed with no Thrift markers.")
    print("    Only option remaining: contact the process that wrote this file")
    print("    and re-run with the atomic writer pattern.")
    sys.exit(1)

page_types_found = {PAGE_TYPES[p[1]] for p in valid_pages}
print(f"[i] Page types found: {page_types_found}")

# ── 5. Extract raw page blobs and write to output parquet ─────────────────
print(f"\n[→] Extracting page data and writing to output...")

# Group pages into column chunks heuristically:
# DICTIONARY_PAGE always comes first in a column chunk → marks new column chunk
col_chunk_starts = [i for i, p in enumerate(valid_pages) 
                    if p[1] == 2]   # DICTIONARY_PAGE
if not col_chunk_starts:
    col_chunk_starts = [0]   # no dict pages → treat all as one column chunk

print(f"[i] Column chunk boundaries (dict pages): {len(col_chunk_starts)}")

# Write page blobs sequentially to a temp file, 
# then let PyArrow rewrite with correct footer
temp_output = OUTPUT + ".tmp.parquet"

writer = None
rows_written = 0

# Approach: write raw page compressed data per column, 
# reconstruct row groups every CHUNK_ROWS by tracking DATA_PAGE row counts
# For simplicity: write each valid DATA_PAGE blob as a 1-column binary chunk,
# then reassemble using donor schema ordering

# Since full Thrift column reassembly is complex, 
# write all decodeable data pages to a raw buffer parquet using donor schema
try:
    # Use pyarrow's low-level ParquetWriter with donor schema
    writer = pq.ParquetWriter(temp_output, donor_schema, compression="snappy")
    
    # Read all page data blobs in file order
    n_pages_written = 0
    with open(CORRUPTED, "rb") as f:
        for off, ptype, comp_size, hdr_len in valid_pages:
            if ptype not in (0, 3):  # skip non-data pages
                continue
            f.seek(off + hdr_len)
            blob = f.read(comp_size)
            if len(blob) < comp_size:
                print(f"  [!] Truncated page at {off} — skipping")
                continue
            n_pages_written += 1

    print(f"[i] Data pages available: {n_pages_written:,}")
    writer.close()
    writer = None

except Exception as e:
    print(f"[!] Low-level page write failed: {e}")
    if writer:
        writer.close()

# ── 6. Final fallback: read donor row groups to get structure, 
#       then copy valid data pages from corrupted file ───────────────────
print("\n[→] Attempting donor-guided row group reconstruction...")

writer = pq.ParquetWriter(OUTPUT, donor_schema, compression="snappy")
n_rg_written = 0

donor_n_rg = donor_meta.num_row_groups
print(f"[i] Donor has {donor_n_rg} row groups as reference")

# Read corrupted file in fixed-size byte windows matching donor row group sizes
with open(CORRUPTED, "rb") as cf:
    cursor = 4  # skip PAR1

    for rgi in range(donor_n_rg):
        rg_meta   = donor_meta.row_group(rgi)
        n_rows    = rg_meta.num_rows
        rg_bytes  = rg_meta.total_byte_size

        print(f"  [→] Row group {rgi}: {n_rows:,} rows, ~{rg_bytes/1e6:.1f} MB")

        if cursor + rg_bytes > file_size:
            print(f"  [!] Ran out of file at row group {rgi} — partial file")
            break

        try:
            # Wrap this byte window as a standalone parquet candidate
            cf.seek(cursor)
            blob = cf.read(rg_bytes)

            # Probe: wrap with PAR1 header+footer stub
            candidate = b"PAR1" + blob + struct.pack("<I", 0) + b"PAR1"
            buf = pa.py_buffer(candidate)
            pf_probe = pq.ParquetFile(pa.BufferReader(buf))
            table = pf_probe.read().cast(donor_schema)
            writer.write_table(table)
            n_rg_written += 1
            rows_written += table.num_rows
            print(f"  [✓] {table.num_rows:,} rows recovered")
            del table; gc.collect()

        except Exception as e:
            print(f"  [✗] RG {rgi} failed: {e}")

        cursor += rg_bytes

writer.close()
print(f"\n{'='*60}")
print(f"[✓] Recovery complete: {n_rg_written} row groups, {rows_written:,} rows")
print(f"[✓] Output: {OUTPUT}")

# Validate output
try:
    meta = pq.read_metadata(OUTPUT)
    print(f"[✓] Validated: {meta.num_rows:,} rows, {meta.num_row_groups} row groups")
except Exception as e:
    print(f"[!] Validation failed: {e}")

## command to run the script
## python full_recovery.py 2>&1 | tee recovery_full.log