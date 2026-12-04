"""prompts.md loads cleanly; conversation search, unanswered questions."""
import re

from langchain_core.messages import AIMessage, HumanMessage

from ml_researcher import conversations
from ml_researcher.prompts import PROMPTS, prompt


def test_no_placeholder_clashes_with_prompt_arguments():
    # prompt(name, **values): a {name} placeholder can never be filled (this broke DOC_CONTEXT once)
    for key, text in PROMPTS.items():
        assert "{name}" not in text, key


def test_prompts_with_placeholders_fill():
    for key, text in PROMPTS.items():
        fields = set(re.findall(r"(?<!\{)\{([a-z_]+)\}(?!\})", text))
        if fields:
            filled = prompt(key, **{f: "X" for f in fields})
            assert "{" + next(iter(fields)) + "}" not in filled, key


def test_unanswered():
    msgs = [HumanMessage("a"), AIMessage("b"), HumanMessage("c"), HumanMessage("d")]
    assert conversations.unanswered(msgs) == [2, 3]


def test_fts_query_quotes_punctuation():
    assert conversations._fts_query('C++ "exact phrase" batch*') == '"C" "exact phrase" "batch"*'


def test_search_finds_words_from_image_transcripts(saver_graph):
    saver, graph = saver_graph
    q = HumanMessage("explain this\n\n<attached_image n=1>\nKL divergence between posteriors\n</attached_image>",
                     additional_kwargs={"images": [], "typed": "explain this"})
    graph.invoke({"messages": [q, AIMessage("It measures...")]}, {"configurable": {"thread_id": "A"}})
    graph.invoke({"messages": [HumanMessage("other"), AIMessage("text")]}, {"configurable": {"thread_id": "B"}})
    conversations.sync(saver.conn, graph)
    hits = conversations.search(saver.conn, graph, "divergence")
    assert [(h["thread_id"], h["role"]) for h in hits] == [("A", "user")]
    conversations.forget(saver.conn, saver, "A")
    conversations.sync(saver.conn, graph)
    assert conversations.search(saver.conn, graph, "divergence") == []
