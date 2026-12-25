# Data and models

No satellite image, height tile or model weight is stored here, except the small example pictures in `results/posthoc/tilt_examples.png` (Sentinel-1 and Copernicus DEM, from TerraMesh). Everything comes from its publisher and keeps its own licence. The scripts expect the layout below.

| What | Used in | Source and version | Where the scripts look |
|---|---|---|---|
| TerraMesh, validation part, Sentinel-1 GRD and heights (the nine `ssl4eos12` shards) | S1, S2a, S2r, S3, S4 (20 m gate), S4b (training and own test images), S5, S7, S8, S10 | Hugging Face `ibm-esa-geospatial/TerraMesh`, revision ada84038 | `data/TerraMesh` |
| TerraMind 1.0 base and its height tokenizer | S1, S2a, S2r, S2b2, S2b3, S3 (repair), S4, S8 (way back), S9 | Hugging Face `ibm-esa-geospatial/TerraMind-1.0-base`, revision fb96c70d; `TerraMind-1.0-Tokenizer-DEM`, revision aba0a565 | `hf/hub` |
| Copernicus-FM base | S3, S9 | Hugging Face, revision e1db406d (CC BY 4.0); model code of its authors at commit da95635d | `hf/copernicus_fm`, `ext/copernicus_fm` |
| SSL4EO-S12, masked autoencoder ViT-B/16 for Sentinel-1 | S5, S9 | Hugging Face `wangyi111/SSL4EO-S12`, `B2_vitb16_mae_ep99_enc.pth`, revision 75c72195 (CC BY 4.0) | `hf/ssl4eo_mae` |
| Sentinel-1 GRD scenes, Copernicus DEM GLO-30, ESA WorldCover for Yukon, Iceland and Kamchatka | S2b2, S2b3, S3, S5, S7, S8, S10 | Google Earth Engine (`COPERNICUS/S1_GRD` and others); needs an account and a project of your own | `data/S2b2_work`, `data/S2b3_work` |
| The same for twelve further regions | S9 | Google Earth Engine, summer 2021 | `data/S9_work` |
| Published 20 m backscatter on the Equi7 grid (`SENTINEL1_SIG0_20M`) | S4b | EODC, STAC catalogue | `data/S4b_work` |
| Copernicus DEM GLO-30 and ESA WorldCover for the five regions of S4b | S4b | Google Earth Engine | `data/S4b_work` |
| Land mask MOD44W and relief from ETOPO1, cells of 0.25 degrees | map of where it can happen | Google Earth Engine; the small file `land.npz` made from them is not stored here | `data/where` |
| Borders of the Equi7 zones | map of where it can happen, S9 | `TUW-GEO/Equi7Grid`, commit 269fdb6c | `data/where` |

The code of Copernicus-FM is not copied into this repository.
`results/inputs/` holds the small lists that the numbers of the paper need: which tiles and places were used, with their coordinates, the split and the outcome of the gates. The places of S9 are in `results/verdict_S9.json`; the places of S4b are not stored here.
`results/per_place/` and `results/per_place_S9.csv` hold r and the size of the answer for every place on the grids and, for the trained networks, for every test image. The answers themselves (height maps) and the trained weights are not stored here; the scripts write them to `data/`.
