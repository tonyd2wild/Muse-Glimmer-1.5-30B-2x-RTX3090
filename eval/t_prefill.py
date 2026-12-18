from t_misc import run, U, LOGIC
s = "prefill"
MATH = "How many integers from 1 to 2000 inclusive are divisible by 6 or by 15, but not by 10?"
run(s, "MATH, assistant prefill 'The answer is'", U(MATH) + [{"role": "assistant", "content": "The answer is"}], max_tokens=2000)
run(s, "LOGIC, assistant prefill 'A is'", U(LOGIC) + [{"role": "assistant", "content": "A is"}], max_tokens=2000)
run(s, "fact, assistant prefill 'Tungsten'", U("What is the chemical symbol for tungsten, and what is its atomic number?")
    + [{"role": "assistant", "content": "Tungsten"}], max_tokens=500)
run(s, "MATH, prefill + reasoning_effort=low", U(MATH) + [{"role": "assistant", "content": "The answer is"}],
    reasoning_effort="low", max_tokens=2000)
