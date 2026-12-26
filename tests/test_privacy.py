from banking_intent.privacy import mask


def test_personal_data_is_masked():
    assert mask("Mail anna.b@example.com or call +49 170 1234567") == "Mail [EMAIL] or call [PHONE]"
    assert mask("From DE89 3704 0044 0532 0130 00 please") == "From [IBAN] please"
    assert mask("Card 4111 1111 1111 1111 is lost") == "Card [CARD] is lost"


def test_normal_numbers_stay():
    text = "I was charged 20 euros twice on 12 May 2024, top up 1000"
    assert mask(text) == text
