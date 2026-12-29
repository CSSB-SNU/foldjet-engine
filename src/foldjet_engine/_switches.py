"""Development switches of the engine: one process-local table, no environment variables.

Every former ``FOLDJET_ENGINE_*`` / ``FJE_*`` / ``FJ_*`` / ``MW_*`` / ``SWA_*`` / ... route, tile and A/B switch is a *name* of this table. The
table starts empty, so every switch has the default its reading site spells (``_sw.ENV.get("NAME", "1")``). A tool or a test changes a switch
inside the process::

    from foldjet_engine import _switches

    with _switches.override(FJE_UP64="0", FOLDJET_ENGINE_TOKEN_CHAIN=0):   # values are stored as strings; True / False -> "1" / "0"
        ...                                                                  # same-process A/B
    _switches.set("FJ_TM_ROWPAD64", 1)                                       # until reset()

Rules
* Nothing here reads ``os.environ`` for those names (an exported ``FJE_UP64=0`` has no effect). The only names also read from the
  environment are the documented *user interface* ones (:data:`USER_ENV`: ``FOLDJET_ENGINE_FP8``, ``FOLDJET_ENGINE_*_FP8``,
  ``FOLDJET_ENGINE_BIAS_LOGITS`` ...); an override of such a name wins over the environment.
* A switch read at *import time* (a module constant such as ``ENABLED = _sw.ENV.get(...)``) takes the value that is set when the module is
  first imported: call :func:`set` / :func:`override` before the import (or use a fresh process). A switch read inside a function is read at
  every call, so :func:`override` around the call is enough.
* An unknown name raises ``KeyError`` (a typo would otherwise silently measure the defaults).
* ``--switch NAME=VALUE`` for pytest: ``tests/conftest.py``; for the tools: ``tools/_switch_args.py`` (:func:`parse_args`).
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator, MutableMapping

#: Switch names (the former variables). ``PREFIXES``: families whose suffix is built at the reading site (``..._CFG_<rows>``, ``..._EPI_<name>``).
NAMES: frozenset[str] = frozenset(
    {
        "ACCURACY_TRACEBACK",
        "BIDIR_FUSED_GBWD",
        "BIDIR_FUSED_SMBWD",
        "BIDIR_FUSED_TAIL",
        "BIDIR_FUSED_TAIL_SAVE",
        "FJE_FRESH_DBIAS",
        "FJE_Q8_RW",
        "FJE_Q8_SLABS",
        "FJE_SHARE_PACK",
        "FJE_T256_FROZEN_BWD",
        "FJE_T256_FROZEN_EPI",
        "FJE_T256_PAD128",
        "FJE_T64_ALL",
        "FJE_T64_INFER",
        "FJE_T64_NOSKIP",
        "FJE_TRANSITION_FROZEN_BWD",
        "FJE_TRIATTN_AF2_FUSED_128",
        "FJE_TRIATTN_FINE",
        "FJE_TRIATTN_FUSED_NOWG",
        "FJE_TRIATTN_KVSPLIT",
        "FJE_TRIATTN_L2H",
        "FJE_TRIATTN_NOFILL",
        "FJE_TRIMUL_FLAT_D128",
        "FJE_TRIMUL_FROZEN_AF2",
        "FJE_TRIMUL_ANYL_K1",
        "FJE_TRIMUL_ANYL_K3",
        "FJE_TRIMUL_FROZEN_BWD",
        "FJE_TRIMUL_ROWPAD_AF2",
        "FJE_TRIMUL_ROWPAD_D128",
        "FJE_TRIMUL_ROWPAD_D128_UNPAD",
        "FJE_TRIMUL_TAILPACK",
        "FJE_TRIMUL_TAILPACK_K1",
        "FJE_UP64",
        "FJE_UP64_SHARE_PACK",
        "FJ_T64_FLAGS",
        "FJ_TM_CLIP",
        "FJ_TM_DXN_LIVE",
        "FJ_TM_DXNLN",
        "FJ_TM_FROZEN_FORMS",
        "FJ_TM_FROZEN_GLUE",
        "FJ_TM_K1F_BAL",
        "FJ_TM_K1F_DYN",
        "FJ_TM_K1WB_BAL",
        "FJ_TM_K1WB_CFG",
        "FJ_TM_K1WB_OFF",
        "FJ_TM_K1WB_REM",
        "FJ_TM_K3U_CFG",
        "FJ_TM_MEMBWD",
        "FJ_TM_PAD_SKIP",
        "FJ_TM_ROWPAD64",
        "FJ_TM_ROWPAD_EVEN128",
        "FJ_TM_ROWS8",
        "FJ_TM_SHARED_KEEP",
        "FJ_TM_UNPAD_NODS",
        "FOLDJET_DESIGN_GLUE_OFF",
        "FOLDJET_ENGINE_APB_B200_BIASNT",
        "FOLDJET_ENGINE_APB_B200_DQB_SMALL",
        "FOLDJET_ENGINE_APB_B200_DXA_FIRST",
        "FOLDJET_ENGINE_APB_B200_EAGER_PACKS",
        "FOLDJET_ENGINE_APB_B200_FRONT",
        "FOLDJET_ENGINE_APB_B200_FRONT_MAX",
        "FOLDJET_ENGINE_APB_B200_FRONT_PB",
        "FOLDJET_ENGINE_APB_B200_FRONT_PDL",
        "FOLDJET_ENGINE_APB_B200_FSPLIT",
        "FOLDJET_ENGINE_APB_B200_FWD_RESERVE",
        "FOLDJET_ENGINE_APB_B200_GEMM_FIRST",
        "FOLDJET_ENGINE_APB_B200_INF_PDL",
        "FOLDJET_ENGINE_APB_B200_KSPLIT",
        "FOLDJET_ENGINE_APB_B200_NOCOPY",
        "FOLDJET_ENGINE_APB_B200_P5",
        "FOLDJET_ENGINE_APB_B200_PAIR_AFTER_LN",
        "FOLDJET_ENGINE_APB_B200_PAIR_BWD_TC",
        "FOLDJET_ENGINE_APB_B200_PAIR_TC",
        "FOLDJET_ENGINE_APB_B200_PBTC_RESERVE",
        "FOLDJET_ENGINE_APB_B200_PB_SPLIT",
        "FOLDJET_ENGINE_APB_B200_PDL",
        "FOLDJET_ENGINE_APB_B200_PF2",
        "FOLDJET_ENGINE_APB_B200_PF2_EVF_MIN_L",
        "FOLDJET_ENGINE_APB_B200_PF2_TMIN",
        "FOLDJET_ENGINE_APB_B200_PF32",
        "FOLDJET_ENGINE_APB_B200_PREP_MB",
        "FOLDJET_ENGINE_APB_B200_SBWD",
        "FOLDJET_ENGINE_APB_B200_SCQB",
        "FOLDJET_ENGINE_APB_B200_SMALL",
        "FOLDJET_ENGINE_APB_B200_SMALL_LONG",
        "FOLDJET_ENGINE_APB_B200_SMALL_NF",
        "FOLDJET_ENGINE_APB_B200_SMALL_NFX",
        "FOLDJET_ENGINE_APB_B200_SMALL_QB",
        "FOLDJET_ENGINE_APB_B200_SM_RESERVE",
        "FOLDJET_ENGINE_APB_B200_STREAMS",
        "FOLDJET_ENGINE_APB_B200_TRF",
        "FOLDJET_ENGINE_APB_B200_TRF256",
        "FOLDJET_ENGINE_APB_H100_FP32_FORK",
        "FOLDJET_ENGINE_ATOMDIT_FP8_B200_MAX_ROWS",
        "FOLDJET_ENGINE_ATOMDIT_FP8_B200_MIN_ROWS",
        "FOLDJET_ENGINE_BIDIR_B200_DYLN_BF16",
        "FOLDJET_ENGINE_BIDIR_B200_LNBWD",
        "FOLDJET_ENGINE_BIDIR_B200_LT",
        "FOLDJET_ENGINE_BIDIR_B200_NATIVE",
        "FOLDJET_ENGINE_BIDIR_B200_SIDE",
        "FOLDJET_ENGINE_BIDIR_B200_SIDE_MAX_L",
        "FOLDJET_ENGINE_BIDIR_SM120_GEMM",
        "FOLDJET_ENGINE_ESM_A100_HOIST",
        "FOLDJET_ENGINE_ESM_A100_INFER",
        "FOLDJET_ENGINE_FP8_TRAIN_DEBUG",
        "FOLDJET_ENGINE_OPM_FP8_CHAI_MINS",
        "FOLDJET_ENGINE_OPM_FP8_FASTACC",
        "FOLDJET_ENGINE_OPM_FP8_GUARD",
        "FOLDJET_ENGINE_OPM_FP8_HEADROOM",
        "FOLDJET_ENGINE_OPM_FP8_MINS",
        "FOLDJET_ENGINE_OPM_FP8_SM120_MINS",
        "FOLDJET_ENGINE_OPM_FP8_TRAIN_DELAYED",
        "FOLDJET_ENGINE_OPM_FP8_TRAIN_HISTORY",
        "FOLDJET_ENGINE_OPM_FP8_TRAIN_MARGIN",
        "FOLDJET_ENGINE_OPM_FP8_TRAIN_MAXCZ",
        "FOLDJET_ENGINE_OPM_FP8_TRAIN_MINL",
        "FOLDJET_ENGINE_OPM_FP8_TRAIN_MINS",
        "FOLDJET_ENGINE_OPM_FP8_TRAIN_OSTORE",
        "FOLDJET_ENGINE_OPM_FP8_TRAIN_SINGLE",
        "FOLDJET_ENGINE_OPM_PROBE",
        "FOLDJET_ENGINE_OPM_ROUTE",
        "FOLDJET_ENGINE_PAIR32_DEFS",
        "FOLDJET_ENGINE_PWA_FP8_BIG_MIN_SN",
        "FOLDJET_ENGINE_PWA_FP8_BIG_N_MULT",
        "FOLDJET_ENGINE_PWA_FP8_BIG_Y",
        "FOLDJET_ENGINE_PWA_FP8_FASTACC",
        "FOLDJET_ENGINE_PWA_FP8_GUARD",
        "FOLDJET_ENGINE_PWA_FP8_HEADROOM",
        "FOLDJET_ENGINE_PWA_FP8_MIN_N",
        "FOLDJET_ENGINE_PWA_FP8_MIN_S",
        "FOLDJET_ENGINE_PWA_FP8_SM120_BIG_MINSN",
        "FOLDJET_ENGINE_PWA_FP8_SM120_MINSN",
        "FOLDJET_ENGINE_PWA_FP8_TRAIN_DO",
        "FOLDJET_ENGINE_PWA_FP8_TRAIN_FASTACC",
        "FOLDJET_ENGINE_PWA_FP8_TRAIN_G3MAP",
        "FOLDJET_ENGINE_PWA_FP8_TRAIN_G3SWZ",
        "FOLDJET_ENGINE_PWA_FP8_TRAIN_HISTORY",
        "FOLDJET_ENGINE_PWA_FP8_TRAIN_IMPL",
        "FOLDJET_ENGINE_PWA_FP8_TRAIN_MARGIN",
        "FOLDJET_ENGINE_PWA_FP8_TRAIN_MIN_S",
        "FOLDJET_ENGINE_PWA_FP8_TRAIN_O8",
        "FOLDJET_ENGINE_PWA_FP8_WIDE_MIN_N",
        "FOLDJET_ENGINE_PWA_FP8_WIDE_MIN_SN",
        "FOLDJET_ENGINE_TDT_EPI",
        "FOLDJET_ENGINE_TDT_EPI_MAX_M",
        "FOLDJET_ENGINE_TDT_EPI_OFF",
        "FOLDJET_ENGINE_TOKEN_B200_BF16_FORK",
        "FOLDJET_ENGINE_TOKEN_B200_BIASNT",
        "FOLDJET_ENGINE_TOKEN_B200_DC_ROWS",
        "FOLDJET_ENGINE_TOKEN_B200_DQB_SIDE",
        "FOLDJET_ENGINE_TOKEN_B200_FINAL",
        "FOLDJET_ENGINE_TOKEN_B200_FOLDS",
        "FOLDJET_ENGINE_TOKEN_B200_GEARLY",
        "FOLDJET_ENGINE_TOKEN_B200_NOGATE_GEMM",
        "FOLDJET_ENGINE_TOKEN_B200_PAIR32",
        "FOLDJET_ENGINE_TOKEN_B200_PAR",
        "FOLDJET_ENGINE_TOKEN_B200_STREAMS",
        "FOLDJET_ENGINE_TOKEN_B200_TF32_KSPLIT",
        "FOLDJET_ENGINE_TOKEN_B200_TF32_QPAIR",
        "FOLDJET_ENGINE_TOKEN_B200_VMN",
        "FOLDJET_ENGINE_TOKEN_B200_VT_MAIN",
        "FOLDJET_ENGINE_TOKEN_B200_VT_RULE",
        "FOLDJET_ENGINE_TOKEN_BIAS_HOIST",
        "FOLDJET_ENGINE_TOKEN_CHAIN",
        "FOLDJET_ENGINE_TOKEN_COND_PACK",
        "FOLDJET_ENGINE_TOKEN_COND_STACK",
        "FOLDJET_ENGINE_TOKEN_DIT_FP8_B200_CTAS",
        "FOLDJET_ENGINE_TOKEN_DIT_FP8_B200_DEFS",
        "FOLDJET_ENGINE_TOKEN_DIT_FP8_B200_RF3",
        "FOLDJET_ENGINE_TOKEN_DIT_FP8_B200_UP",
        "FOLDJET_ENGINE_TOKEN_DIT_FP8_MIN_ROWS",
        "FOLDJET_ENGINE_TOKEN_DIT_FP8_TRAIN_FUSE_Q8",
        "FOLDJET_ENGINE_TOKEN_DIT_FP8_TRAIN_GRAD",
        "FOLDJET_ENGINE_TOKEN_DIT_FP8_TRAIN_MIN_ROWS",
        "FOLDJET_ENGINE_TOKEN_DIT_TRAIN_BYTES",
        "FOLDJET_ENGINE_TOKEN_H100_STREAMS",
        "FOLDJET_ENGINE_TOKEN_H100_VT_MAIN",
        "FOLDJET_ENGINE_TOKEN_NATIVE64",
        "FOLDJET_ENGINE_TOKEN_NATIVE64_ATTN_MAXL",
        "FOLDJET_ENGINE_TOKEN_NATIVE64_FIXED",
        "FOLDJET_ENGINE_TOKEN_T64_MAXL",
        "FOLDJET_ENGINE_TOKEN_TIGHT_FUSED",
        "FOLDJET_ENGINE_TOKEN_UP_CUBLAS_ROWS",
        "FOLDJET_ENGINE_TRANSITION_FP8_ABL",
        "FOLDJET_ENGINE_TRANSITION_FP8_FUSED",
        "FOLDJET_ENGINE_TRANSITION_FP8_FUSED_FLAGS",
        "FOLDJET_ENGINE_TRANSITION_FP8_G1",
        "FOLDJET_ENGINE_TRANSITION_FP8_G2",
        "FOLDJET_ENGINE_TRANSITION_FP8_GUARD",
        "FOLDJET_ENGINE_TRANSITION_FP8_HEADROOM",
        "FOLDJET_ENGINE_TRANSITION_FP8_MINROWS",
        "FOLDJET_ENGINE_TRANSITION_FP8_PAIRB",
        "FOLDJET_ENGINE_TRANSITION_FP8_SIGT",
        "FOLDJET_ENGINE_TRANSITION_FP8_SLOTS",
        "FOLDJET_ENGINE_TRANSITION_FP8_WIDTHS",
        "FOLDJET_ENGINE_TRANSITION_SM100_NVCC",
        "FOLDJET_ENGINE_TRIATTN_B200_BO_L128",
        "FOLDJET_ENGINE_TRIATTN_B200_BO_PLANES",
        "FOLDJET_ENGINE_TRIATTN_B200_BWD_PRE",
        "FOLDJET_ENGINE_TRIATTN_B200_CORE_PDL",
        "FOLDJET_ENGINE_TRIATTN_B200_D16",
        "FOLDJET_ENGINE_TRIATTN_B200_D16C",
        "FOLDJET_ENGINE_TRIATTN_B200_D16QS_POLY",
        "FOLDJET_ENGINE_TRIATTN_B200_D16QS_POLY2",
        "FOLDJET_ENGINE_TRIATTN_B200_DBROWS",
        "FOLDJET_ENGINE_TRIATTN_B200_DETERMINISTIC_WGRAD",
        "FOLDJET_ENGINE_TRIATTN_B200_FP8_MINS",
        "FOLDJET_ENGINE_TRIATTN_B200_FP8_MINS64",
        "FOLDJET_ENGINE_TRIATTN_B200_FP8_QK_KINDS",
        "FOLDJET_ENGINE_TRIATTN_B200_FP8_QK_MINS",
        "FOLDJET_ENGINE_TRIATTN_B200_FP8_QK_PASS",
        "FOLDJET_ENGINE_TRIATTN_B200_GATE_BIAST",
        "FOLDJET_ENGINE_TRIATTN_B200_HB",
        "FOLDJET_ENGINE_TRIATTN_B200_HB64",
        "FOLDJET_ENGINE_TRIATTN_B200_HW",
        "FOLDJET_ENGINE_TRIATTN_B200_HW_MIN",
        "FOLDJET_ENGINE_TRIATTN_B200_HW_NG",
        "FOLDJET_ENGINE_TRIATTN_B200_HW_NH",
        "FOLDJET_ENGINE_TRIATTN_B200_HW_NW",
        "FOLDJET_ENGINE_TRIATTN_B200_HW_TILES",
        "FOLDJET_ENGINE_TRIATTN_B200_KVQ_BRANCH",
        "FOLDJET_ENGINE_TRIATTN_B200_L128",
        "FOLDJET_ENGINE_TRIATTN_B200_L128_TRAIN",
        "FOLDJET_ENGINE_TRIATTN_B200_L128_TRAIN_D128",
        "FOLDJET_ENGINE_TRIATTN_B200_POLY",
        "FOLDJET_ENGINE_TRIATTN_B200_POLY64",
        "FOLDJET_ENGINE_TRIATTN_B200_POLY64QS",
        "FOLDJET_ENGINE_TRIATTN_B200_QS",
        "FOLDJET_ENGINE_TRIATTN_B200_QS_MIN_L",
        "FOLDJET_ENGINE_TRIATTN_B200_QS_MIN_L16",
        "FOLDJET_ENGINE_TRIATTN_B200_QS_MIN_L64",
        "FOLDJET_ENGINE_TRIATTN_B200_SIDE",
        "FOLDJET_ENGINE_TRIATTN_B200_TALLK",
        "FOLDJET_ENGINE_TRIATTN_B200_WFOLD",
        "FOLDJET_ENGINE_TRIATTN_BARE",
        "FOLDJET_ENGINE_TRIATTN_D64_MINS",
        "FOLDJET_ENGINE_TRIATTN_SM120_FP8_D64_MINL",
        "FOLDJET_ENGINE_TRIATTN_SM120_FP8_D64_QK",
        "FOLDJET_ENGINE_TRIATTN_SM120_FP8_GUARD",
        "FOLDJET_ENGINE_TRIATTN_SM120_FP8_MINL",
        "FOLDJET_ENGINE_TRIATTN_SM120_FP8_PVONLY",
        "FOLDJET_ENGINE_TRIATTN_SM120_FP8_QK",
        "FOLDJET_ENGINE_TRIATTN_SPLIT",
        "FOLDJET_ENGINE_TRIMUL_BIDIR_NOWS",
        "FOLDJET_ENGINE_TRIMUL_BIDIR_PORT_K3",
        "FOLDJET_ENGINE_TRIMUL_D256_L192_PORT",
        "FOLDJET_ENGINE_TRIMUL_D256_ODD64_BALANCE",
        "FOLDJET_ENGINE_TRIMUL_FP8_D512",
        "FOLDJET_ENGINE_TRIMUL_FP8_FASTACC",
        "FOLDJET_ENGINE_TRIMUL_FP8_GUARD",
        "FOLDJET_ENGINE_TRIMUL_FP8_HEADROOM",
        "FOLDJET_ENGINE_TRIMUL_FP8_K1",
        "FOLDJET_ENGINE_TRIMUL_FP8_MINL",
        "FOLDJET_ENGINE_TRIMUL_FP8_RECORD",
        "FOLDJET_ENGINE_TRIMUL_FP8_SCALE",
        "FOLDJET_ENGINE_TRIMUL_INCOMING_TRANSPOSED",
        "FOLDJET_ENGINE_TRIMUL_K1_BALANCE",
        "FOLDJET_ENGINE_TRIMUL_K1_BWD_BALANCE",
        "FOLDJET_ENGINE_TRIMUL_K1_DYNAMIC",
        "FOLDJET_ENGINE_TRIMUL_K1_NATIVE64",
        "FOLDJET_ENGINE_TRIMUL_K1_SAVE_BALANCE",
        "FOLDJET_ENGINE_TRIMUL_K1_SAVE_T64",
        "FOLDJET_ENGINE_TRIMUL_K3_BALANCE",
        "FOLDJET_ENGINE_TRIMUL_K3_SAVE_BALANCE",
        "FOLDJET_ENGINE_TRIMUL_K3_T64",
        "FOLDJET_LIGAND_BACKWARD",
        "FOLDJET_LIGAND_KERNELS",
        "FOLDJET_LIGAND_SAVE",
        "FP8_PV",
        "FP8_PV_D64",
        "FP8_PV_FRONT_MIN_S",
        "FP8_PV_FUSED",
        "FP8_PV_HL",
        "FP8_PV_MIN_S",
        "FP8_PV_UNFUSED",
        "FP8_QK",
        "FP8_VSCALE_AUTO",
        "MWE_PWA_LWG",
        "MWE_SWA_FFN_F16W",
        "MWE_SWA_FFN_MT",
        "MW_ESM_FORK",
        "MW_ESM_TT",
        "MW_F8_ABL",
        "MW_F8_DEFS",
        "MW_F8_PTXAS",
        "MW_F8_SQABL",
        "MW_LD10_B3",
        "MW_LD10_PG",
        "MW_LD10_T",
        "MW_LD11_EP",
        "MW_LD11_K64",
        "MW_LD11_PRW",
        "MW_LD11_PW",
        "MW_LD11_SB",
        "MW_LD12_EB",
        "MW_LD12_EBR",
        "MW_LD12_EBRS",
        "MW_LD12_EE",
        "MW_LD12_EER",
        "MW_LD13_GB",
        "MW_LD14_BIG",
        "MW_LD14_F16",
        "MW_LD14_PRW",
        "MW_LD14_XB",
        "MW_LD15_1R",
        "MW_LD5_PQ",
        "MW_LD5_PRQ",
        "MW_LD6_PAIR",
        "MW_LD7_UPPAIR",
        "MW_LD8_EB",
        "MW_TR8_DEFS",
        "MW_TR8_PTXAS",
        "PP_DEV_PTXASV",
        "PRETUNE_TRACEBACK",
        "SC_PAGE_SIZE",
        "SC_PHYS_PAGES",
        "SIG_TANH",
        "SPEED_TRACEBACK",
        "SWA_CSB",
        "SWA_CSB_MIN",
        "SWA_CSB_SIZES",
        "SWA_CSPLIT",
        "SWA_CSPLIT_MIN",
        "SWA_CSPLIT_SIZES",
        "SWA_DCG",
        "SWA_DCG_MAX_ROWS",
        "SWA_DCG_NS",
        "SWA_DCX",
        "SWA_DCX_NAME",
        "SWA_DWCL",
        "SWA_DWCL_MAX",
        "SWA_DWCL_R",
        "SWA_DWCL_X",
        "SWA_DWGX",
        "SWA_DWM_KERNEL",
        "SWA_DWM_SPLIT",
        "SWA_DWS",
        "SWA_DWS_CL",
        "SWA_DXP",
        "SWA_DYF",
        "SWA_EARLYFORMS",
        "SWA_EVAL_OUTNORM",
        "SWA_EVAL_RW",
        "SWA_F32IO_TRAIN",
        "SWA_FEATDWK",
        "SWA_GCAST_IN_PDL",
        "SWA_GCAST_PDL",
        "SWA_GLUE8",
        "SWA_GPREP",
        "SWA_GPREP_IN_PDL",
        "SWA_GPREP_PDL",
        "SWA_GTAIL_PDL",
        "SWA_KSPLIT_DC",
        "SWA_KSPLIT_DX",
        "SWA_MOD0_MAIN",
        "SWA_N1_GLUE",
        "SWA_PAIR1T",
        "SWA_PROBE_SKIP",
        "SWA_ROPE_SIDE",
        "SWA_SAVE_LATE",
        "SWA_SAVE_LATE_BPS",
        "SWA_SAVE_LATE_MAX_ROWS",
        "SWA_SCATTER8",
        "SWA_SILU_ONCE",
        "SWA_TF32PRE",
        "TRIATTN_B200_L128_GB",
        "TRIATTN_B200_PDL",
        "TRIMUL_B200_L128",
        "TRIMUL_B200_RF3",
        "TRIMUL_CTR_ALL",
        "TRIMUL_K1W_FOLD",
        "TRIMUL_K1W_FOLD128_MAXL",
        "TRIMUL_K1W_FOLD64",
        "TRIMUL_K1W_FOLD_MAXL",
        "TRIMUL_K3H_FOLD",
        "TRIMUL_K3W_D128",
        "TRIMUL_K3W_OST",
        "TRIMUL_K3W_OST_GROUP",
        "TRIMUL_K3W_OST_MINL",
        "TRIMUL_K3W_OST_PDL",
        "TRIMUL_K3W_XF",
        "TRIMUL_PACK",
    }
)
PREFIXES: tuple[str, ...] = ("FOLDJET_ENGINE_PAIR32_", "FOLDJET_ENGINE_TDT_EPI_", "FOLDJET_ENGINE_TRANSITION_FP8_SM120_")
#: Documented user interface that stays readable from the environment (FP8 policies, pair-bias logits precision).
USER_ENV: frozenset[str] = frozenset(
    {
        "FOLDJET_ENGINE_ATOMDIT_FP8",
        "FOLDJET_ENGINE_ATOMDIT_FP8_B200",
        "FOLDJET_ENGINE_BIAS_LOGITS",
        "FOLDJET_ENGINE_FP8",
        "FOLDJET_ENGINE_FP8_MODEL",
        "FOLDJET_ENGINE_FP8_TRAIN",
        "FOLDJET_ENGINE_OPM_FP8",
        "FOLDJET_ENGINE_OPM_FP8_TRAIN",
        "FOLDJET_ENGINE_PWA_FP8",
        "FOLDJET_ENGINE_PWA_FP8_B200",
        "FOLDJET_ENGINE_PWA_FP8_TRAIN",
        "FOLDJET_ENGINE_TOKEN_DIT_FP8",
        "FOLDJET_ENGINE_TOKEN_DIT_FP8_B200",
        "FOLDJET_ENGINE_TOKEN_DIT_FP8_TRAIN",
        "FOLDJET_ENGINE_TRANSITION_FP8",
        "FOLDJET_ENGINE_TRANSITION_FP8_SM120",
        "FOLDJET_ENGINE_TRIMUL_FP8",
    }
)

def _known(name: str) -> bool:
    return name in NAMES or name in USER_ENV or name.startswith(PREFIXES)


def _text(value: object) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    return str(value)


class _Switches(MutableMapping):
    """``os.environ``-shaped view of the switch table (what the former ``os.environ.get("NAME", d)`` reads became)."""

    def __init__(self) -> None:
        self._v: dict[str, str] = {}

    def __getitem__(self, name: str) -> str:
        if name in self._v:
            return self._v[name]
        if name in USER_ENV and name in os.environ:
            return os.environ[name]
        raise KeyError(name)

    def __setitem__(self, name: str, value: object) -> None:
        if not _known(name):
            raise KeyError(f"{name!r} is not a switch of foldjet_engine._switches (see NAMES)")
        self._v[name] = _text(value)

    def __delitem__(self, name: str) -> None:
        if name not in self._v:
            raise KeyError(name)
        del self._v[name]

    def __iter__(self) -> Iterator[str]:
        seen = dict.fromkeys(self._v)
        seen.update(dict.fromkeys(k for k in USER_ENV if k in os.environ))
        return iter(seen)

    def __len__(self) -> int:
        return len(list(iter(self)))

    def __contains__(self, name: object) -> bool:
        return name in self._v or (name in USER_ENV and name in os.environ)

    def copy(self) -> dict[str, str]:
        return dict(self.items())

    def clear(self) -> None:
        self._v.clear()


#: The table, ``os.environ``-shaped: ``ENV.get("NAME", default)``, ``"NAME" in ENV``, ``ENV["NAME"] = "1"``.
ENV = _Switches()


def get(name: str, default: str | None = None) -> str | None:
    return ENV.get(name, default)


def set(name: str, value: object | None) -> None:  # noqa: A001
    """Set a switch (``None``: back to its default)."""
    if value is None:
        ENV._v.pop(name, None)
        if not _known(name):
            raise KeyError(f"{name!r} is not a switch of foldjet_engine._switches (see NAMES)")
    else:
        ENV[name] = value


def reset() -> None:
    """Every switch back to its default."""
    ENV._v.clear()


def snapshot() -> dict[str, str]:
    """The switches set now (name -> text); what a tool records next to a measurement."""
    return dict(ENV._v)


@contextlib.contextmanager
def override(**values: object) -> Iterator[None]:
    """Set switches for a ``with`` block (``None`` removes one for the block); the previous values come back on exit."""
    for name in values:
        if not _known(name):
            raise KeyError(f"{name!r} is not a switch of foldjet_engine._switches (see NAMES)")
    old = {name: ENV._v.get(name) for name in values}
    try:
        for name, value in values.items():
            set(name, value)
        yield
    finally:
        for name, value in old.items():
            if value is None:
                ENV._v.pop(name, None)
            else:
                ENV._v[name] = value


def parse_pairs(pairs: list[str] | None) -> dict[str, str]:
    """``["NAME=VALUE", ...]`` (the ``--switch`` option of the tools and of pytest) -> a dict, names checked."""
    out: dict[str, str] = {}
    for p in pairs or ():
        name, sep, value = p.partition("=")
        if not sep or not _known(name):
            raise ValueError(f"--switch {p!r}: expected NAME=VALUE with NAME a switch of foldjet_engine._switches")
        out[name] = value
    return out


def apply_pairs(pairs: list[str] | None) -> dict[str, str]:
    """Set the ``--switch`` pairs for the rest of the process; returns them."""
    got = parse_pairs(pairs)
    for name, value in got.items():
        set(name, value)
    return got


def apply_argv(argv: list[str]) -> list[str]:
    """Strip ``--switch NAME=VALUE`` (also ``--switch=NAME=VALUE``) pairs from ``argv`` (``sys.argv`` of a tool), set them, return the rest."""
    rest, pairs, it = [], [], iter(argv)
    for a in it:
        if a == "--switch":
            pairs.append(next(it, ""))
        elif a.startswith("--switch="):
            pairs.append(a[len("--switch=") :])
        else:
            rest.append(a)
    apply_pairs(pairs)
    return rest
