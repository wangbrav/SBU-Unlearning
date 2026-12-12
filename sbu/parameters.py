def print_number_of_trainable_model_parameters(model):
    trainable_model_params = 0
    all_model_params = 0
    for _, param in model.named_parameters():
        all_model_params += param.numel()
        if param.requires_grad:
            trainable_model_params += param.numel()
    return f"trainable model parameters: {trainable_model_params}\nall model parameters: {all_model_params}\npercentage of trainable model parameters: {100 * trainable_model_params / all_model_params:.2f}%"

def maybe_resize_token_embeddings(model, tokenizer, allow_shrink: bool = False, verbose: bool = True) -> bool:


    try:
        model_vocab = model.get_input_embeddings().weight.shape[0]
    except Exception:
        model_vocab = model.get_output_embeddings().weight.shape[0]
    tok_vocab = len(tokenizer)

    if tok_vocab == model_vocab:
        if verbose:
            print(f"Vocabulary sizes match: {tok_vocab}")
        return False

    if tok_vocab < model_vocab and not allow_shrink:
        if verbose:
            print(f"Keeping embedding size: tokenizer({tok_vocab}) <= model({model_vocab})")
        return False

    if tok_vocab < model_vocab and allow_shrink:
        if verbose:
            print(f"[WARNING] Shrinking embeddings: model {model_vocab} to tokenizer {tok_vocab}")
        model.resize_token_embeddings(tok_vocab)
        return True

    # tok_vocab > model_vocab
    msg = (f"Tokenizer vocabulary ({tok_vocab}) exceeds model vocabulary ({model_vocab}). "
           f"For device_map='auto' or quantization, expand embeddings before sharding or quantizing, or use a matching tokenizer.")
    print("[maybe_resize_token_embeddings] " + msg)
    raise ValueError(msg)
