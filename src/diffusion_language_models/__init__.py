from diffusion_language_models.set_diffusion.tokenizer import get_tokenizer, encode_tokens, initialize_letter_tokenizer

if __name__ == "__main__":
    text = open("tinyshakespear.txt").read()
    initialize_letter_tokenizer(text)
    _, _, vocab_size, mask_id = get_tokenizer()
    data = encode_tokens(list(text))

    print(data, vocab_size, mask_id)
    size = data.size(0)

    print(data.reshape(64, size // 64))