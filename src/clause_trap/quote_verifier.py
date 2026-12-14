"""Only allow quotes at the exact original character offsets."""


def verify_quote_in_source(source_text, exact_quote, start_char, end_char):
    return bool(exact_quote and 0 <= start_char < end_char <= len(source_text)
                and source_text[start_char:end_char] == exact_quote)


def filter_verified_flags(source_text, candidate_flags):
    return [flag.model_copy(update={"quote_verified_in_source": True})
            for flag in candidate_flags
            if verify_quote_in_source(source_text, flag.exact_quote, flag.start_char, flag.end_char)]
