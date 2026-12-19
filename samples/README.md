Demo chips served by `GET /v1/samples`. The files here now are small **synthetic** chips so the service runs out of the box.
`notebooks/BD532_data_download.ipynb` (step 5) replaces them with three real chips from the test split:
`sample_sar_dark.npz`, `sample_nosar.npz`, `sample_light_shadow.npz`. `bad_bands.npz` (4 bands) is used by the Postman 422 test.
