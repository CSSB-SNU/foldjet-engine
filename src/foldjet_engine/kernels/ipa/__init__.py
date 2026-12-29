"""Invariant point attention (AlphaFold 2's structure module), ``modules/ipa.py``.

``common.py`` holds what both backends share: the packed query / key features, the autograd Function and the backward's contractions.
``triton/`` is the portable kernel pair, ``cuda/`` the H100 (sm_90a) one.
"""
