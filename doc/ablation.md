# Ablation variants

Each patch in `patches/ablation` replaces one simplification of cujpegxl by its exact counterpart, to measure what it costs in compression. Nothing else is tuned to the change. The replacements are not optimized, so their speed means nothing.

| Variant | cujpegxl | Replacement |
|---|---|---|
| `A2` | Transform size chosen by a simplified cost of the luma channel | libjxl's cost of all three channels, for the same transforms |
| `A3` | Erosion of the masking field within 32x32 tiles | Erosion over the whole plane |
| `A4` | Adaptive quantization in half precision, with approximate divisions and roots | Single precision, exact divisions and roots |
| `A5` | XYB conversion with approximate logarithm and exponential | `powf` and `cbrtf` |
| `A6` | DCT on tensor cores, coefficients in half precision | Single precision |
| `A6b` | X and B planes and their sharpening filter in half precision | Single precision |
| `A7` | Median and median absolute deviation of the quantization field from a histogram | Exact values, by sorting |
| `A9` | Chroma from luma by least squares | libjxl's iterative fit |
| `A14a` | Entropy-coding contexts in at most 32 clusters, by k-means | libjxl's clustering, at most 128 clusters |
| `A14b` | 4 iterations of k-means | Until convergence, at most 256 iterations |

If `A14b` does not converge, `program.log` of the run says so.
