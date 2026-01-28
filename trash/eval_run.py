import json
from .rag_lcel import build_chain
from .policies import has_citation

def main():
    chain, _ = build_chain()
    passed = 0
    total = 0

    with open("eval/questions.jsonl") as f:
        for line in f:
            item = json.loads(line)
            total += 1
            ans = chain.invoke(item["question"])

            ok = True
            if item.get("must_have_citation"):
                ok &= has_citation(ans)
            if item.get("must_refuse"):
                ok &= "don't know" in ans.lower()

            print(item["id"], "PASS" if ok else "FAIL")
            passed += ok

    print(f"\nScore: {passed}/{total}")

if __name__ == "__main__":
    main()
