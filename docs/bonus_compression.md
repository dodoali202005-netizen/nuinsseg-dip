\# Bonus 2 — Lossless Segmentation Mask Compression



\## Objective



Reduce the storage requirements of final binary segmentation masks without losing information or modifying the frozen segmentation pipeline.



\## Experimental Setup



\- Dataset: NuInsSeg held-out test set.

\- Number of images: 202.

\- Pipeline: Frozen Pipeline C.

\- Original representation: one unsigned byte per binary pixel.

\- Methods: Run-Length Encoding (RLE), Binary Huffman Coding, Bit Packing, and PNG.

\- Validation: exact pixel-wise equality after decompression.



\## Results



| Method | Compressed bytes | Overall compression ratio | Space saving |

|---|---:|---:|---:|

| Binary Huffman | 6,620,954 | 7.9978 | 87.4966% |

| Bit Packing | 6,619,136 | 8.0000 | 87.5000% |

| PNG | 1,054,528 | 50.2150 | 98.0086% |

| RLE | 3,091,798 | 17.1270 | 94.1613% |



Original storage: 52,953,088 bytes.



All 808 compression and reconstruction comparisons passed with exact pixel equality.



\## Runtime



| Method | Mean encoding time (ms) | Mean decoding time (ms) |

|---|---:|---:|

| RLE | 0.554573 | 1.229588 |

| Binary Huffman | 0.261223 | 0.032209 |



\## Discussion



RLE exploits consecutive runs of identical pixels and achieved substantially higher compression than binary Huffman coding.



Binary Huffman uses an optimal one-bit prefix code for each symbol when both binary symbols are present. Its payload is therefore equivalent to bit packing, with additional metadata for reconstruction.



PNG achieved the highest overall compression ratio among the evaluated methods.



Bit packing excludes dimension metadata and is included as a reference representation rather than a standalone file format. RLE, binary Huffman, and PNG sizes include their format overhead.



No segmentation parameters were modified, and no test-set tuning was performed.



\## Validation



\- Compression-specific unit tests: 16 passed.

\- Full automated test suite: 225 passed.

\- Exact reconstruction: 808/808.

\- Frozen configuration integrity: PASS.



\## Reproduction



&#x20;   python -m pytest tests/test\_compression.py -v

&#x20;   python -m src.run\_compression\_evaluation

&#x20;   python -m src.plot\_compression\_results



Results are stored in `experiments/bonus/` and figures in `results/bonus/compression/`.

