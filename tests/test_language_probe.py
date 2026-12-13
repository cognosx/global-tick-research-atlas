"""Language recall probe (no network)."""
import pandas as pd

from gtra import language_probe as LP


def test_block_a_hit():
    assert LP.block_a_hit("Иксодовые клещи Ixodes persulcatus в Сибири")
    assert LP.block_a_hit("Tick-borne encephalitis in Poland")
    assert not LP.block_a_hit("Клещевой энцефалит в Сибири") and not LP.block_a_hit("硬蜱的分布")
    assert not LP.block_a_hit("A stick insect")                     # "tick" inside a word is not a hit


def test_summary():
    d = pd.DataFrame({"oa_id": ["W1", "W2", "W3"], "oa_title": ["клещи", "Ixodes ricinus клещи", "蜱"],
                      "oa_abstract": ["", "", ""], "oa_keywords": ["", "", ""],
                      "probe_language": ["ru", "ru|uk", "zh"]})
    s = LP.summary(LP.new_records(d), in_corpus={"W2"}).set_index("lang")
    assert s.loc["ru"].tolist() == [2, 1, 1, 1] and s.loc["zh", "candidates"] == 1
