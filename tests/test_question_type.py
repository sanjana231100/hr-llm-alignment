from eval.by_type import question_text, question_type


def test_question_text_strips_the_turn_markers():
    prompt = "\n\nHuman: What is the leave policy?\n\nAssistant:"
    assert question_text(prompt) == "What is the leave policy?"


def test_career_rules_are_first_match():
    assert question_type("career:1:0", "Human: What salary can I earn? Assistant:") == "career_pay"
    # salary is checked before progression, so pay wins when both words appear
    both = "Human: What salary growth path should I expect? Assistant:"
    assert question_type("career:2:0", both) == "career_pay"
    assert question_type("career:3:0", "Human: What is the growth path? Assistant:") == "career_progression"
    assert question_type("career:4:0", "Human: Which programming language matters? Assistant:") == "career_skills_tools"
    # "software engineer" must not match the software rule
    role = "Human: What does a software engineer do? Assistant:"
    assert question_type("career:5:0", role) == "career_role"
    assert question_type("career:6:0", "Human: Tell me a joke Assistant:") == "career_other"


def test_policy_rules_ignore_the_source_name():
    leave = "Human: How does compensatory off work? Assistant:"
    assert question_type("strova:aa:0", leave) == "leave_time_off"
    assert question_type("syncora:aa:0", leave) == "leave_time_off"
    assert question_type("strova:bb:0", "Human: How are performance reviews run? Assistant:") == "performance"
    other = "Human: Who approves a vendor contract? Assistant:"
    assert question_type("syncora:cc:0", other) == "policy_compliance"
