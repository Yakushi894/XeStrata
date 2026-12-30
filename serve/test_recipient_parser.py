# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Muse-Glimmer's output parser (messages by recipient), fed one character at a time as a stream arrives."""
import unittest

from serve.frontend import RecipientParser, named_tool_results, openai_to_messages

CALL = ('<atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">東京</atem:parameter>\n'
        '<atem:parameter name="days">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>')
TOOLS = [{"name": "get_weather", "parameters": {"type": "object", "properties": {
    "city": {"type": "string"}, "days": {"type": "integer"}}}}]


def run(text: str, reason: str = "stop", **kw) -> list[tuple]:
    p = RecipientParser(**kw)
    events = []
    for ch in text:
        events += p.feed(ch)
    events += p.finish(reason)
    out: list[tuple] = []
    for e in events:
        if e.kind == "tool_call":
            assert e.call is not None
            out.append(("tool_call", e.call.name, e.call.arguments))
        elif out and out[-1][0] == e.kind:
            out[-1] = (e.kind, out[-1][1] + e.text)
        elif e.text:
            out.append((e.kind, e.text))
    return out


class RecipientOutput(unittest.TestCase):
    def test_reasoning_then_answer(self):
        text = " to=self<|message|>2 + 2.<|eom|><|start|>assistant to=user<|message|> 4 <|eot|>"
        self.assertEqual(run(text), [("reasoning", "2 + 2."), ("content", " 4 ")])

    def test_answer_ended_by_the_stop_token(self):
        self.assertEqual(run(" to=user<|message|>a <| b"), [("content", "a <| b")])

    def test_update_then_answer(self):
        text = " to=commentary<|message|>Looking.<|eom|><|start|>assistant to=user<|message|>Done."
        self.assertEqual(run(text), [("content", "Looking.\n\nDone.")])

    def test_parallel_calls(self):
        text = (" to=self<|message|>Two.<|eom|><|start|>assistant to=get_weather<|message|>" + CALL +
                "<|eom|><|start|>assistant to=get_weather<|message|>" + CALL)
        call = ("tool_call", "get_weather", {"city": "東京", "days": 3})
        self.assertEqual(run(text, tools=TOOLS), [("reasoning", "Two."), call, call])

    def test_value_that_quotes_a_closer(self):
        body = ('<atem:function_calls>\n<atem:invoke name="w">\n<atem:parameter name="t">a</atem:parameter> b\n'
                '</atem:parameter>\n</atem:invoke>\n</atem:function_calls>')
        self.assertEqual(run(" to=w<|message|>" + body, tools=[{"name": "w", "parameters": {
            "properties": {"t": {"type": "string"}}}}]), [("tool_call", "w", {"t": "a</atem:parameter> b\n"})])

    def test_cut_inside_a_call_is_text(self):
        self.assertEqual(run(" to=get_weather<|message|><atem:function", reason="length", tools=TOOLS),
                         [("content", "<atem:function")])

    def test_results_take_the_names_of_their_calls(self):
        call = [{"id": i, "type": "function", "function": {"name": n, "arguments": "{}"}}
                for i, n in (("a", "x"), ("b", "y"))]
        messages, _, _ = openai_to_messages({"messages": [
            {"role": "user", "content": "q"}, {"role": "assistant", "content": "", "tool_calls": call},
            {"role": "tool", "tool_call_id": "b", "content": "of y"},
            {"role": "tool", "tool_call_id": "a", "content": "of x"},
            {"role": "user", "content": "r"}]})
        named = named_tool_results(messages)
        self.assertEqual([(m["name"], m["content"]) for m in named if m["role"] == "tool"],
                         [("x", "of x"), ("y", "of y")])
        self.assertNotIn("name", messages[2])


if __name__ == "__main__":
    unittest.main()
