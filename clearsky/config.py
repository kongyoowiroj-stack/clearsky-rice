"""Constants shared by every module. Band order = the chips exported from the PAWICH project."""
BANDS = ["B2", "B3", "B4", "B8", "B11", "B12"]
WAVELENGTHS_NM = [490.0, 560.0, 665.0, 842.0, 1610.0, 2190.0]
N_BANDS = len(BANDS)
BLUE, GREEN, RED, NIR = 0, 1, 2, 3
N_GEO = 4            # shadow field P + 3 auxiliary geometry channels
N_SAR = 6            # [m zVV, m zVH, m z(VH-VV), m z(theta), m, m tau]  (PAWICH-SAR design A3)
SAR_MASK = 4         # index of m inside the SAR block
DIL = 7              # shadow gate G = (P > 0.02) dilated by 7 px
CORE_P, EDGE_P = 0.5, 0.05
MIN_CORE_PIXELS = 100
SAR_NAMES = ["zVV", "zVH", "zVH-VV", "zTheta", "sar_mask", "sar_tau"]
GEO_NAMES = ["P", "geometry_G", "darkness_D", "cloud_distance"]   # aux channels written by tools/gee_download.py
INPUT_NAMES = BANDS + GEO_NAMES + SAR_NAMES

# region name -> land type, used for the fairness analysis (edit to match your regions)
LAND_TYPE_KEYWORDS = [("rice", "rice"), ("paddy", "rice"), ("urban", "urban"), ("bangkok", "urban"),
                      ("forest", "forest"), ("khaoyai", "forest"), ("inthanon", "forest"), ("park", "forest")]


def land_type(region: str) -> str:
    r = region.lower()
    for key, kind in LAND_TYPE_KEYWORDS:
        if key in r:
            return kind
    return "other"


def chip_land_type(meta: dict) -> str:
    """Land type of a chip: the ESA WorldCover label stored by tools/gee_download.py, else from the region name."""
    return meta.get("land_type") or land_type(meta.get("region", ""))
