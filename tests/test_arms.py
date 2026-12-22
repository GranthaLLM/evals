"""Setup code for the retrieval, judge, Mitrasamgraha and ByT5 arms. All text here is made up or public domain mantra."""
import pytest

from grantha_evals import byt5, client, judge, mitrasamgraha, models, retrieval, translate
from grantha_evals.models import Model

ITEM = {"sanskrit": "अग्निमीळे पुरोहितं यज्ञस्य देवमृत्विजम्", "english": "I praise the fire, the household priest, the god who serves the sacrifice."}


def pair(sanskrit, english="An unrelated English sentence about rivers and clouds."):
    return {"sanskrit": sanskrit, "english": english}


@pytest.mark.parametrize(
    "leak",
    [
        pair("agnim īḷe purohitaṃ yajñasya devam ṛtvijam"),  # other script, words split apart
        pair("hotāraṃ ratnadhātamam agnim īḷe purohitaṃ yajñasya devam ṛtvijam || 1 ||"),  # inside a longer unit
        pair("purohitaṃ yajñasya devam"),  # part of the item
        pair("tat savitur vareṇyaṃ bhargo devasya", ITEM["english"]),  # same translation
    ],
)
def test_overlapping_pairs_are_screened_out(leak):
    assert retrieval.screen([leak], [ITEM]) == []


def test_unrelated_pairs_stay_and_short_ones_go():
    keep = pair("tat savitur vareṇyaṃ bhargo devasya dhīmahi")
    assert retrieval.screen([keep, pair("om")], [ITEM]) == [keep]


# Rigveda 1.1
LONG = (
    "अग्निमीळे पुरोहितं यज्ञस्य देवमृत्विजम् । होतारं रत्नधातमम् ॥ "
    "अग्निः पूर्वेभिर्ऋषिभिरीड्यो नूतनैरुत । स देवाँ एह वक्षति ॥ अग्निना रयिमश्नवत् पोषमेव दिवेदिवे । यशसं वीरवत्तमम् ॥"
)
FILLER = "tat savitur vareṇyaṃ bhargo devasya dhīmahi dhiyo yo naḥ pracodayāt pūrṇam adaḥ pūrṇam idaṃ pūrṇāt pūrṇam udacyate "


def quoting(words):
    return pair(f"{FILLER}{FILLER}{words} {FILLER}{FILLER}")


@pytest.mark.parametrize(
    "words",
    [
        "agniḥ pūrvebhir ṛṣibhir īḍyo",  # 25 letters, a small share of either unit
        "nūtanair uta sa devām̐ eha vakṣati",  # across a danda
        "rayiṁ aśnavat poṣam eva divedive",  # another spelling of the anusvara
    ],
)
def test_a_quotation_inside_a_long_pair_is_screened_out(words):
    assert retrieval.screen([quoting(words)], [{"sanskrit": LONG, "english": "unused"}]) == []


def test_a_few_shared_words_are_not_a_quotation():
    kept = quoting("agniḥ pūrvebhir")
    assert retrieval.screen([kept], [{"sanskrit": LONG, "english": "unused"}]) == [kept]


def test_a_half_verse_shorter_than_a_run_is_enough():
    half = "sa devām̐ eha vakṣati yajñam"  # 22 letters
    assert len(retrieval.squash(half)) in range(retrieval.MIN_LETTERS, retrieval.RUN)
    item = {"sanskrit": f"{half} । {LONG}", "english": "unused"}
    assert retrieval.screen([quoting(half)], [item]) == []


def test_colophons_alone_do_not_drop_a_pair():
    colophon = " iti śrīmahāpurāṇe prathamaskandhe prathamo 'dhyāyaḥ"
    kept = pair(FILLER + colophon)
    assert retrieval.screen([kept], [{"sanskrit": LONG + colophon, "english": "unused"}]) == [kept]


@pytest.mark.parametrize(
    "a,b",
    [("saṁskṛta", "saṃskṛta"), ("saṅkara", "saṃkara"), ("pañca", "paṃca"), ("śānti", "śāṃti"), ("phalam ca", "phalaṃ ca"), ("kr\u0325ta", "kṛta")],
)
def test_spellings_of_one_word_squash_alike(a, b):
    assert retrieval.squash(a) == retrieval.squash(b)


def test_retrieval_puts_the_closest_pair_last():
    pairs = [pair("tat savitur vareṇyaṃ bhargo"), pair("pūrṇam adaḥ pūrṇam idaṃ"), pair("saha nāv avatu saha nau bhunaktu")]
    assert retrieval.retriever(pairs)("पूर्णमदः पूर्णमिदम्", 2)[-1] == pairs[1]


def test_zero_shot_prompt_is_unchanged_so_the_cache_stays_valid():
    assert translate.prompt("क") == [{"role": "user", "content": translate.INSTRUCTION + "क"}]


def test_examples_follow_the_script_of_the_question():
    content = translate.prompt("क", [pair("śānti", "peace")])[0]["content"]
    assert "Sanskrit: शान्ति\nEnglish: peace" in content and content.endswith("Sanskrit: क\nEnglish:")


def test_a_judge_of_the_candidates_family_is_refused():
    def model(name):
        return Model(name, name, "u", "k", family=name.split("-")[0])

    judge.require_independent(model("gpt-oss"), [model("gemma-4")])
    with pytest.raises(SystemExit, match="gemma-3"):
        judge.require_independent(model("gemma-4"), [model("qwen-3"), model("gemma-3")])


def test_every_configured_model_declares_a_family(monkeypatch):
    monkeypatch.setattr(models, "_secret", lambda what, env, file: "k")
    assert all(models.load(n).family for n in models.names())


def test_mqm_is_floored_at_zero():
    assert (judge.mqm(6), judge.mqm(130)) == (94, 0)


def test_noise_floor_uses_items_parsed_in_both_runs():
    first = {"c": [{"id": 1, "penalty": 5}, {"id": 2, "penalty": 0}, {"id": 3, "penalty": 1}]}
    second = {"c": [{"id": 1, "penalty": 0}, {"id": 2, "penalty": 5}, {"id": 3, "penalty": None}]}
    assert judge.noise_floor(first, second) == {"c": {"n": 2, "mean_abs_diff": 5, "diff_of_means": 0}}


def test_a_repeat_is_asked_afresh():
    model, req = Model("m", "id", "http://x", "k"), {"a": 1}
    assert client._cache_path(model, "/p", req) == client._cache_path(model, "/p", req, 0) != client._cache_path(model, "/p", req, 1)


def test_mitrasamgraha_ids_carry_no_text(tmp_path):
    (tmp_path / "w.tsv").write_text("ka\tone\nbroken line\nkha\ttwo\n", encoding="utf-8")
    items = mitrasamgraha.load(tmp_path)
    assert [i["id"] for i in items] == ["w:1", "w:3"]
    assert mitrasamgraha.sample(items, 1) == items[:1]


def test_byt5_sees_iast_and_answers_in_devanagari():
    assert byt5.encode("देवालयः") == "S devālayaḥ"
    assert byt5.decode("deva_ālayaḥ") == ("देव", "आलयः")
