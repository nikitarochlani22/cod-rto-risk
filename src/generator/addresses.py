"""Step 4 of the generator: write an address for each customer.

The address TEXT is what the model sees. The address TYPE (complete,
no_house_number, junk) is hidden ground truth kept for the oracle file.
"""
import numpy as np
import pandas as pd

AREAS = ["Gandhi Nagar", "Shiv Colony", "Station Nagar", "Ram Nagar", "Nehru Colony", "Shanti Vihar",
         "Rajendra Nagar", "Indira Colony", "Laxmi Nagar", "Patel Nagar", "Ambedkar Nagar", "Subhash Colony",
         "Krishna Puri", "Model Town", "Civil Lines", "Sector 17", "Sector 4", "Adarsh Nagar", "Vivek Vihar",
         "Saket Colony", "Ganesh Nagar", "Azad Nagar", "Sai Baba Colony", "Housing Board Colony"]
ROADS = ["MG Road", "Station Road", "Tilak Road", "Nehru Marg", "Main Road", "Ring Road", "Bypass Road",
         "Hospital Road", "College Road", "Bazaar Road", "Link Road", "Court Road"]
SOCIETIES = ["Lotus Apartments", "Sunrise Society", "Green Park Residency", "Shree Ganesh Apartment",
             "Royal Enclave", "Silver Oak Society", "Krishna Heights", "Om Sai Residency"]
LANDMARKS = ["SBI Bank", "Hanuman Mandir", "Railway Crossing", "Govt School", "Water Tank", "Big Bazaar",
             "Bus Stand", "Petrol Pump", "Shiv Mandir", "Post Office", "Masjid", "Gurudwara",
             "Primary Health Centre", "Panchayat Bhawan", "Kirana Store", "Medical Store"]
JUNK = [".", "xyz", "home", "call me", "near station", "na", "ghar", "same", "abc", "test address"]
MASH = ["asdf", "qwerty", "asdfgh", "aaaa", "zxcv", "jjjj", "qwe qwe", "sdfsdf"]


def _pick(rng, items, n):
    return np.array(items, dtype=object)[rng.integers(0, len(items), n)]


def _complete(rng, n, hinglish):
    num = rng.integers(1, 999, n)
    sub = rng.integers(1, 40, n)
    style = rng.integers(0, 4, n)
    area, road, soc, lm = _pick(rng, AREAS, n), _pick(rng, ROADS, n), _pick(rng, SOCIETIES, n), _pick(rng, LANDMARKS, n)
    out = []
    for i in range(n):
        if style[i] == 0:
            base = f"H No {num[i]}, {area[i]}"
        elif style[i] == 1:
            base = f"Flat {num[i]}, {soc[i]}, {road[i]}"
        elif style[i] == 2:
            base = f"{chr(65 + num[i] % 6)}-{num[i]}, {soc[i]}, {road[i]}"
        else:
            base = f"{num[i]}/{sub[i]}, {area[i]}"
        tail = f", {lm[i]} ke paas" if hinglish[i] else f", near {lm[i]}"
        out.append(base + (tail if rng.random() < 0.6 else ""))
    return out


def _no_house_number(rng, n, hinglish):
    area, road, lm, lm2 = _pick(rng, AREAS, n), _pick(rng, ROADS, n), _pick(rng, LANDMARKS, n), _pick(rng, LANDMARKS, n)
    style = rng.integers(0, 4, n)
    out = []
    for i in range(n):
        if hinglish[i]:
            options = [f"{road[i].split()[0]} chowk se left, {lm[i]} ke saamne",
                       f"ph krke aana, {lm[i]} ke paas",
                       f"{lm[i]} ke peeche wala ghar",
                       f"{area[i]}, {lm[i]} ke saamne wali gali"]
        else:
            options = [f"near {lm[i]}, {road[i]}",
                       f"Opp. {lm[i]}, {area[i]}",
                       f"{area[i]}, behind {lm2[i]}",
                       f"call before delivery, near {lm[i]}"]
        out.append(options[style[i]])
    return out


def _junk(rng, n, mash_share):
    mash = rng.random(n) < mash_share
    return np.where(mash, _pick(rng, MASH, n), _pick(rng, JUNK, n)).tolist()


def make_addresses(customers, pincodes, cfg, rng):
    """Return one address per customer (customer_id, address text, hidden type, flags)."""
    n = len(customers)
    tier = customers["tier"].to_numpy()
    ctype = customers["hidden_type"].to_numpy()

    probs = np.array([[cfg["type_by_tier"][t][k] for k in ("complete", "no_house_number", "junk")] for t in tier])
    probs[:, 2] *= np.array([cfg["junk_multiplier_by_type"][c] for c in ctype])
    probs /= probs.sum(axis=1, keepdims=True)
    u = rng.random(n)
    kind = np.where(u < probs[:, 0], "complete", np.where(u < probs[:, 0] + probs[:, 1], "no_house_number", "junk"))

    hinglish = rng.random(n) < np.array([cfg["hinglish_rate_by_tier"][t] for t in tier])

    text = np.empty(n, dtype=object)
    for k, fn in [("complete", lambda m: _complete(rng, m.sum(), hinglish[m])),
                  ("no_house_number", lambda m: _no_house_number(rng, m.sum(), hinglish[m])),
                  ("junk", lambda m: _junk(rng, m.sum(), cfg["keyboard_mash_share_of_junk"]))]:
        m = kind == k
        text[m] = fn(m)

    # Some customers type a pincode from another state
    mis_p = np.array([cfg["pincode_mismatch_rate"].get(c, cfg["pincode_mismatch_rate"]["default"]) for c in ctype])
    mismatch = rng.random(n) < mis_p
    typed = customers["home_pincode"].to_numpy().copy()
    other = pincodes["pincode"].to_numpy()[rng.integers(0, len(pincodes), mismatch.sum())]
    typed[mismatch] = other

    return pd.DataFrame({
        "customer_id": customers["customer_id"],
        "address": text,
        "address_type": kind,                        # hidden ground truth
        "address_hinglish": (hinglish & (kind != "junk")).astype(int),
        "typed_pincode": typed,                      # what the customer entered
        "pincode_typo": mismatch.astype(int),        # hidden ground truth
    })