import pytest

from banking_intent.privacy import mask


def test_personal_data_is_masked():
    assert mask("Mail anna.b@example.com or call +49 170 1234567") == "Mail [EMAIL] or call [PHONE]"
    assert mask("From DE89 3704 0044 0532 0130 00 please") == "From [IBAN] please"
    assert mask("Card 4111 1111 1111 1111 is lost") == "Card [CARD] is lost"


def test_normal_numbers_stay():
    text = "I was charged 20 euros twice on 12 May 2024, top up 1000"
    assert mask(text) == text


@pytest.mark.parametrize("number", ["+49 (0)170 1234567", "(040) 123456-78", "040/1234567", "0170.123.45.67"])
def test_phone_numbers_in_other_notations(number):
    assert mask("Call " + number + " today") == "Call [PHONE] today"


def test_iban_in_small_letters():
    assert mask("my iban is de89 3704 0044 0532 0130 00 thanks") == "my iban is [IBAN] thanks"
    assert mask("NL91 ABNA 0417 1643 00") == "[IBAN]"
