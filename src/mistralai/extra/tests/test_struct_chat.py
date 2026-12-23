import json
import unittest
from ..struct_chat import (
    convert_to_parsed_chat_completion_response,
    ParsedChatCompletionResponse,
    ParsedChatCompletionChoice,
    ParsedAssistantMessage,
)
from mistralai.client.models import (
    ChatCompletionResponse,
    UsageInfo,
    ChatCompletionChoice,
    AssistantMessage,
    ThinkChunk,
    TextChunk,
)
from pydantic import BaseModel, ValidationError


class Explanation(BaseModel):
    explanation: str
    output: str


class MathDemonstration(BaseModel):
    steps: list[Explanation]
    final_answer: str


mock_cc_response = ChatCompletionResponse(
    id="c0271b2098954c6094231703875ca0bc",
    object="chat.completion",
    model="mistral-large-latest",
    usage=UsageInfo(prompt_tokens=75, completion_tokens=220, total_tokens=295),
    created=1737727558,
    choices=[
        ChatCompletionChoice(
            index=0,
            message=AssistantMessage(
                content='{\n  "final_answer": "x = -4",\n  "steps": [\n    {\n      "explanation": "Start with the given equation.",\n      "output": "8x + 7 = -23"\n    },\n    {\n      "explanation": "Subtract 7 from both sides to isolate the term with x.",\n      "output": "8x = -23 - 7"\n    },\n    {\n      "explanation": "Simplify the right side of the equation.",\n      "output": "8x = -30"\n    },\n    {\n      "explanation": "Divide both sides by 8 to solve for x.",\n      "output": "x = -30 / 8"\n    },\n    {\n      "explanation": "Simplify the fraction to get the final answer.",\n      "output": "x = -4"\n    }\n  ]\n}',
                tool_calls=None,
                prefix=False,
                role="assistant",
            ),
            finish_reason="stop",
        )
    ],
)


expected_response: ParsedChatCompletionResponse = ParsedChatCompletionResponse(
    choices=[
        ParsedChatCompletionChoice(
            index=0,
            message=ParsedAssistantMessage(
                content='{\n  "final_answer": "x = -4",\n  "steps": [\n    {\n      "explanation": "Start with the given equation.",\n      "output": "8x + 7 = -23"\n    },\n    {\n      "explanation": "Subtract 7 from both sides to isolate the term with x.",\n      "output": "8x = -23 - 7"\n    },\n    {\n      "explanation": "Simplify the right side of the equation.",\n      "output": "8x = -30"\n    },\n    {\n      "explanation": "Divide both sides by 8 to solve for x.",\n      "output": "x = -30 / 8"\n    },\n    {\n      "explanation": "Simplify the fraction to get the final answer.",\n      "output": "x = -4"\n    }\n  ]\n}',
                tool_calls=None,
                prefix=False,
                role="assistant",
                parsed=MathDemonstration(
                    steps=[
                        Explanation(
                            explanation="Start with the given equation.",
                            output="8x + 7 = -23",
                        ),
                        Explanation(
                            explanation="Subtract 7 from both sides to isolate the term with x.",
                            output="8x = -23 - 7",
                        ),
                        Explanation(
                            explanation="Simplify the right side of the equation.",
                            output="8x = -30",
                        ),
                        Explanation(
                            explanation="Divide both sides by 8 to solve for x.",
                            output="x = -30 / 8",
                        ),
                        Explanation(
                            explanation="Simplify the fraction to get the final answer.",
                            output="x = -4",
                        ),
                    ],
                    final_answer="x = -4",
                ),
            ),
            finish_reason="stop",
        )
    ],
    created=1737727558,
    id="c0271b2098954c6094231703875ca0bc",
    model="mistral-large-latest",
    object="chat.completion",
    usage=UsageInfo(prompt_tokens=75, completion_tokens=220, total_tokens=295),
)


class TestConvertToParsedChatCompletionResponse(unittest.TestCase):
    def test_convert_to_parsed_chat_completion_response(self):
        output = convert_to_parsed_chat_completion_response(
            mock_cc_response, MathDemonstration
        )
        self.assertEqual(output, expected_response)

    def test_convert_to_parsed_chat_completion_response_with_reasoning_chunks(self):
        reasoning_response = ChatCompletionResponse(
            id="chunked-response",
            object="chat.completion",
            model="mistral-medium-3-5",
            usage=UsageInfo(prompt_tokens=10, completion_tokens=20, total_tokens=30),
            created=1737727558,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=AssistantMessage(
                        content=[
                            ThinkChunk(
                                thinking=[
                                    TextChunk(text="Compute 8x + 7 = -23 step by step.")
                                ]
                            ),
                            TextChunk(
                                text='{"steps": [], "final_answer": "x = -4"}'
                            ),
                        ],
                        role="assistant",
                    ),
                    finish_reason="stop",
                )
            ],
        )
        output = convert_to_parsed_chat_completion_response(
            reasoning_response, MathDemonstration
        )
        assert output.choices is not None
        assert output.choices[0].message is not None
        self.assertEqual(output.choices[0].message.parsed, MathDemonstration(steps=[], final_answer="x = -4"))

    def test_convert_to_parsed_chat_completion_response_with_only_reasoning_chunks(self):
        reasoning_only_response = ChatCompletionResponse(
            id="reasoning-only-response",
            object="chat.completion",
            model="mistral-medium-3-5",
            usage=UsageInfo(prompt_tokens=10, completion_tokens=20, total_tokens=30),
            created=1737727558,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=AssistantMessage(
                        content=[
                            ThinkChunk(
                                thinking=[
                                    TextChunk(text="Still reasoning about the answer.")
                                ]
                            ),
                        ],
                        role="assistant",
                    ),
                    finish_reason="stop",
                )
            ],
        )
        output = convert_to_parsed_chat_completion_response(
            reasoning_only_response, MathDemonstration
        )
        assert output.choices is not None
        assert output.choices[0].message is not None
        self.assertIsNone(output.choices[0].message.parsed)

    def test_convert_to_parsed_chat_completion_response_with_non_object_json(self):
        for content, json_type in [
            ("[1, 2, 3]", "array"),
            ("42", "number"),
            ('"x = -4"', "string"),
            ("true", "boolean"),
            ("null", "null"),
        ]:
            with self.subTest(content=content):
                response = mock_cc_response.model_copy(deep=True)
                assert response.choices is not None
                assert response.choices[0].message is not None
                response.choices[0].message.content = content
                with self.assertRaises(ValidationError) as ctx:
                    convert_to_parsed_chat_completion_response(
                        response, MathDemonstration
                    )
                errors = ctx.exception.errors()
                self.assertEqual(len(errors), 1)
                self.assertEqual(errors[0]["type"], "json_not_object")
                self.assertEqual(
                    errors[0]["msg"],
                    f"Expected a JSON object to parse into MathDemonstration, got a JSON {json_type}",
                )


    def test_convert_keeps_partial_content_when_finish_reason_is_length(self):
        for content in ['{"number":', [TextChunk(text='{"number":')]]:
            with self.subTest(content=content):
                response = mock_cc_response.model_copy(deep=True)
                assert response.choices is not None
                assert response.choices[0].message is not None
                response.choices[0].message.content = content
                response.choices[0].finish_reason = "length"

                output = convert_to_parsed_chat_completion_response(
                    response, MathDemonstration
                )
                choice = output.choices[0]
                assert choice.message is not None
                self.assertEqual(choice.finish_reason, "length")
                self.assertEqual(choice.message.content, content)
                self.assertIsNone(choice.message.parsed)

    def test_convert_still_parses_valid_json_when_finish_reason_is_length(self):
        response = mock_cc_response.model_copy(deep=True)
        response.choices[0].finish_reason = "length"
        output = convert_to_parsed_chat_completion_response(
            response, MathDemonstration
        )
        choice = output.choices[0]
        assert choice.message is not None
        self.assertEqual(choice.message.parsed, expected_response.choices[0].message.parsed)

    def test_convert_still_raises_on_malformed_json_when_finish_reason_is_stop(self):
        response = mock_cc_response.model_copy(deep=True)
        response.choices[0].message.content = '{"number":'
        with self.assertRaises(json.JSONDecodeError):
            convert_to_parsed_chat_completion_response(response, MathDemonstration)


if __name__ == "__main__":
    unittest.main()
