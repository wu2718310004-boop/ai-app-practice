# -*- coding: utf-8 -*-
"""命令行问答演示：python run_demo.py "你的问题"
不带参数时跑一个默认问题。
"""
import sys
import rag


def main():
    query = " ".join(sys.argv[1:]) or "工作满三年有多少天年假？"
    index = rag.build_index()
    result = rag.answer(query, index)
    print("问题:", query)
    print("-" * 40)
    print(result["answer"])
    print("-" * 40)
    print("命中来源:", result["sources"])
    print("相关度分数:", result["scores"])


if __name__ == "__main__":
    main()
