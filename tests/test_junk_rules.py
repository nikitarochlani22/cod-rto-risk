"""Junk-address rules: wider lists and a random-word check catch more fake addresses at checkout,
without changing a single training feature."""
from pathlib import Path

import pandas as pd
import pytest

from src.features.build import load_feature_config, looks_random, place_words

ROOT = Path(__file__).resolve().parents[1]
PINS = ROOT / "data" / "interim" / "pincodes_ref.parquet"
pytestmark = pytest.mark.skipif(not PINS.exists(), reason="needs data/interim/pincodes_ref.parquet")


@pytest.fixture(scope="module")
def cfg_words():
    cfg = load_feature_config()
    return cfg, place_words(pd.read_parquet(PINS), cfg)


def _flags(addresses, cfg, words):
    a = pd.Series(addresses).astype(str).str.strip().str.lower()
    digits = a.str.count(r"\d")
    mash = (a.str.contains(cfg["keyboard_patterns"]) & (digits == 0)) | looks_random(a, words, cfg["random_word_threshold"])
    return a.isin(set(cfg["junk_words"])), mash


def test_common_fake_addresses_are_flagged(cfg_words):
    cfg, words = cfg_words
    junk, mash = _flags(["test", "Test", "abcde", "dummy", "xyz", "asdfgh", "qwerty", "dfghjk", "zxcvbn",
                         "jhgfetytugj", "poiuyt", "lkjhg", "hnmkd", "mnbvcx", "jkxaxb", "sdkjfh", "kxzqp"], cfg, words)
    assert (junk | mash).all()


def test_real_addresses_and_place_names_are_not_flagged(cfg_words):
    cfg, words = cfg_words
    junk, mash = _flags(["H No 12, Gali 4, near Shiv Mandir, Laxmi Nagar", "Flat 402, Shanti Apartments, Sector 21",
                         "Ward 7, near bus stand, Rampur road", "Laxmi Nagar, Delhi", "Motihari, Bihar",
                         "Maharashtra", "Jharkhand", "Chhattisgarh", "Bhubaneswar", "Tiruchirappalli", "Koramangala",
                         "Whitefield", "Andheri", "Bandra", "Powai", "Guwahati", "Aizawl", "Thiruvananthapuram"], cfg, words)
    assert not (junk | mash).any()


@pytest.mark.skipif(not (ROOT / "data" / "interim" / "features.parquet").exists(), reason="needs the feature table")
def test_training_features_unchanged(cfg_words):
    """The wider rules must give exactly the flags the model was trained on."""
    cfg, words = cfg_words
    logged = pd.read_parquet(ROOT / "data" / "generated" / "orders_logged.parquet", columns=["order_id", "address"])
    feats = pd.read_parquet(ROOT / "data" / "interim" / "features.parquet",
                            columns=["order_id", "addr_junk_word", "addr_keyboard_mash"])
    m = logged.merge(feats, on="order_id")
    junk, mash = _flags(m.address, cfg, words)
    assert (junk.astype(int).to_numpy() == m.addr_junk_word.to_numpy()).all()
    assert (mash.astype(int).to_numpy() == m.addr_keyboard_mash.to_numpy()).all()
