class Tokenizer:
    def __init__(self):
        self.word2idx = {
            "<PAD>": 0,
            "<START>": 1,
            "<END>": 2,
            "<UNK>": 3
        }
        self.idx2word = {v: k for k, v in self.word2idx.items()}
        self.vocab_size = 4

    def build_vocab(self, captions):
        for sentence in captions:
            for word in sentence.lower().split():
                if word not in self.word2idx:
                    idx = len(self.word2idx)
                    self.word2idx[word] = idx
                    self.idx2word[idx] = word
        self.vocab_size = len(self.word2idx)

    def encode(self, sentence):
        tokens = [self.word2idx["<START>"]]
        for word in sentence.lower().split():
            tokens.append(self.word2idx.get(word, self.word2idx["<UNK>"]))
        tokens.append(self.word2idx["<END>"])
        return tokens

    def decode(self, tokens):
        words = []
        for t in tokens:
            if t == self.word2idx["<END>"]:
                break
            if t > 3:
                words.append(self.idx2word[t])
        return " ".join(words)
