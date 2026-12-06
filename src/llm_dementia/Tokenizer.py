class Tokenizer:
    def __init__(self, vocabulary):
        self.vocab_encode = {str(k): int(v) for k, v in vocabulary.items()}
        self.vocab_decode = {v: k for k, v in self.vocab_encode.items()}

    def encode(self, text):
        return [self.vocab_encode.get(char, self.vocab_encode["<unk>"]) for char in text]

    def decode(self, indices):
        return "".join([self.vocab_decode.get(idx, "<unk>") for idx in indices])

    @staticmethod
    def create_vocab(dataset):
        vocab = {
            token: index
            for index, token in enumerate(sorted(list(set(dataset))))
        }
        
        # Adding unknown token
        vocab["<unk>"] = len(vocab)

        return vocab