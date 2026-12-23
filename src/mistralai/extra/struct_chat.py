import json
from typing import Generic

from mistralai.client.models import (
    AssistantMessage,
    ChatCompletionChoice,
    ChatCompletionResponse,
    TextChunk,
)
from .utils.response_format import CustomPydanticModel, pydantic_model_from_json


class ParsedAssistantMessage(AssistantMessage, Generic[CustomPydanticModel]):
    parsed: CustomPydanticModel | None


class ParsedChatCompletionChoice(ChatCompletionChoice, Generic[CustomPydanticModel]):
    message: ParsedAssistantMessage[CustomPydanticModel] | None  # type: ignore


class ParsedChatCompletionResponse(ChatCompletionResponse, Generic[CustomPydanticModel]):
    choices: list[ParsedChatCompletionChoice[CustomPydanticModel]] | None  # type: ignore


def convert_to_parsed_chat_completion_response(
    response: ChatCompletionResponse,
    response_format: type[CustomPydanticModel],
) -> ParsedChatCompletionResponse[CustomPydanticModel]:
    parsed_choices = []

    if response.choices:
        for choice in response.choices:
            if choice.message:
                parsed_message: ParsedAssistantMessage = ParsedAssistantMessage(
                    **choice.message.model_dump(),
                    parsed=None
                )
                finish_reason = getattr(choice.finish_reason, "value", choice.finish_reason)
                allow_partial_content = finish_reason == "length"

                def parse_content(text: str) -> CustomPydanticModel | None:
                    try:
                        return pydantic_model_from_json(json.loads(text), response_format)
                    except json.JSONDecodeError:
                        if allow_partial_content:
                            return None
                        raise

                if isinstance(parsed_message.content, str):
                    parsed_message.parsed = parse_content(parsed_message.content)
                elif parsed_message.content is None:
                    parsed_message.parsed = None
                elif isinstance(parsed_message.content, list):
                    final_text = "".join(
                        chunk.text
                        for chunk in parsed_message.content
                        if isinstance(chunk, TextChunk)
                    )
                    if not final_text:
                        parsed_message.parsed = None
                    else:
                        parsed_message.parsed = parse_content(final_text)
                else:
                    raise TypeError(f"Unexpected type for message.content: {type(parsed_message.content)}")
                choice_dict = choice.model_dump()
                choice_dict["message"] = parsed_message
                parsed_choice: ParsedChatCompletionChoice = ParsedChatCompletionChoice(**choice_dict)
                parsed_choices.append(parsed_choice)
            else:
                parsed_choice = ParsedChatCompletionChoice(**choice.model_dump())
                parsed_choices.append(parsed_choice)
    response_dict = response.model_dump()
    response_dict["choices"] = parsed_choices
    return ParsedChatCompletionResponse(**response_dict)
