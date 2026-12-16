"""Supplied code for Lab 5. Both notebooks provide the functions students write."""

import math
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import torch
from torch import nn
import torch.nn.functional as F


class Vocabulary:
    """Keep character IDs consistent across training, validation and generation."""

    def __init__(self, letters, device):
        self.letters = letters
        self.ids = {c: i for i, c in enumerate(letters)}
        self.device = device

    def encode(self, text):
        unknown = set(text) - self.ids.keys()
        if not text or unknown:
            raise ValueError(f"Use a nonempty prompt from your text. Unknown characters: {unknown}")
        return torch.tensor([self.ids[c] for c in text], device=self.device)

    def decode(self, ids):
        return "".join(self.letters[i] for i in ids.tolist())


class Corpus:
    """Read the books, reserve the ending and fit a smoothed bigram model."""

    def __init__(self, folder="data"):
        paths = sorted(Path(folder).glob("*.txt"))
        if not paths:
            raise FileNotFoundError("Put a UTF-8 .txt file in data/. In Colab, see Start here.")
        self.text = "\n\n".join(p.read_text(encoding="utf-8-sig") for p in paths)
        if len(self.text) < 4:
            raise ValueError("Choose a longer text. A few pages or more work best.")

        cut = min(int(0.9 * len(self.text)), len(self.text) - 2)
        self.train, self.valid = self.text[:cut], self.text[cut:]
        self.prompt = "ROMEO.\n" if "ROMEO.\n" in self.train else self.train[:10]
        self.message = self.prompt
        if "O Romeo, " in self.train and "JULIET.\n" in self.train:
            self.message = "JULIET.\nO Romeo, "

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.vocab = Vocabulary(sorted(set(self.text)), device)
        self.pairs = Counter(zip(self.train, self.train[1:]))
        self.totals = Counter(self.train[:-1])
        print("Files", ", ".join(p.name for p in paths))
        print(f"{device} · {len(self.text):,} characters · {len(self.vocab.letters)} distinct")

    def probability(self, a, b):
        return (self.pairs[a, b] + 0.1) / (self.totals[a] + 0.1 * len(self.vocab.letters))

    def bigram_sample(self, start, n, seed=5):
        rng = random.Random(seed)
        result = start
        for _ in range(n):
            weights = [self.probability(result[-1], b) for b in self.vocab.letters]
            result += rng.choices(self.vocab.letters, weights=weights)[0]
        return result


# Exercise 1. Draw training windows and keep validation targets fixed.

def check_pairs(split_pairs):
    example = torch.tensor([[2, 0, 1, 3, 0], [1, 2, 3, 4, 5]])
    x, y = split_pairs(example)
    assert x.tolist() == [[2, 0, 1, 3], [1, 2, 3, 4]], "Drop the last column of each row."
    assert y.tolist() == [[0, 1, 3, 0], [2, 3, 4, 5]], "Shift each row one position forward."
    print("Pairs correct. In row 1 the next character after ID 2 has ID", y[0, 0].item())


class Batches:
    def __init__(self, data, split_pairs, window, batch_size):
        if min(window, batch_size) <= 0:
            raise ValueError("Use positive values in Training settings.")
        self.data = data
        self.split_pairs = split_pairs
        self.batch_size = batch_size
        self.context = min(window, len(data.train) - 1, len(data.valid) - 1)
        self.train_ids = data.vocab.encode(data.train)
        self.offsets = torch.arange(self.context + 1, device=data.vocab.device)

        # Each target occurs once. A window's final target starts the next window.
        self.n_windows = max(1, min(1536, len(data.valid) - 1) // self.context)
        held_out = data.valid[:self.n_windows * self.context + 1]
        self.held_ids = data.vocab.encode(held_out)
        self.validation = self.validation_pairs(self.held_ids)
        costs = [-math.log(data.probability(a, b)) for a, b in zip(held_out, held_out[1:])]
        self.bigram_loss = sum(costs) / len(costs)

    def validation_pairs(self, ids):
        rows = ids.unfold(0, self.context + 1, self.context)[:self.n_windows]
        return self.split_pairs(rows)

    def draw(self, ids):
        starts = torch.randint(len(ids) - self.context, (self.batch_size, 1), device=ids.device)
        return self.split_pairs(ids[starts + self.offsets])

    def show_example(self):
        torch.manual_seed(5)
        x, y = self.draw(self.train_ids)
        print("Input ", repr(self.data.vocab.decode(x[0])))
        print("Target", repr(self.data.vocab.decode(y[0])))
        print("Batch shape", tuple(x.shape))


# Exercise 2. Compare the three-token example with the masked Lecture 8 matrices.

def check_attention(Z, A):
    expected = torch.tensor([[1., 0., 0.], [0.3302, 0.6698, 0.], [0.2483, 0.2483, 0.5035]])
    torch.testing.assert_close(A[0], expected, atol=1e-4, rtol=0)
    torch.testing.assert_close(Z[0], expected[:, :2], atol=1e-4, rtol=0)
    print("Causal weights", A[0], sep="\n")


# Exercise 3. PyTorch registers the layers here. The notebooks define the forward passes.

@dataclass
class Architecture:
    width: int
    depth: int
    block_forward: Callable
    model_forward: Callable

    def build(self, vocab, context):
        if min(self.width, self.depth) <= 0:
            raise ValueError("Use positive width and depth.")
        torch.manual_seed(8)
        return TinyGPT(self, vocab, context).to(vocab.device)


class DecoderBlock(nn.Module):
    def __init__(self, width, block_forward):
        super().__init__()
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.norm1 = nn.LayerNorm(width)
        self.ff = nn.Sequential(
            nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width)
        )
        self.norm2 = nn.LayerNorm(width)
        self.block_forward = block_forward

    def forward(self, X):
        return self.block_forward(self, X)


class TinyGPT(nn.Module):
    def __init__(self, architecture, vocab, context):
        super().__init__()
        self.vocab = vocab
        self.context = context
        width = architecture.width
        self.token = nn.Embedding(len(vocab.letters), width)
        self.position = nn.Embedding(context, width)
        self.layers = nn.ModuleList(
            DecoderBlock(width, architecture.block_forward) for _ in range(architecture.depth)
        )
        self.head = nn.Linear(width, len(vocab.letters))
        self.model_forward = architecture.model_forward

    def forward(self, ids):
        return self.model_forward(self, ids)


@torch.no_grad()
def check_model(architecture, batches):
    vocab = batches.data.vocab
    net = architecture.build(vocab, batches.context)
    x, _ = batches.draw(batches.train_ids)
    changed = x.clone()
    changed[:, -1] = (x[:, -1] + 1) % len(vocab.letters)
    original, weights = net(x)
    altered, _ = net(changed)
    assert original.shape == (*x.shape, len(vocab.letters)), "Return one logit per character."
    assert weights.shape == (*x.shape, batches.context), "Return one attention matrix per row."
    if batches.context > 1 and len(vocab.letters) > 1:
        torch.testing.assert_close(original[:, :-1], altered[:, :-1])
        print("Earlier logits agree. Logit shape", tuple(original.shape))
    else:
        print("Shapes correct. Use a longer, varied text to check causality.")


@dataclass
class Trainer:
    batches: Batches
    architecture: Architecture
    next_loss: Callable
    train_step: Callable
    learning_rate: float

    def check_step(self):
        # The target probabilities in the two positions are 0.8 and 0.6.
        logits = torch.log(torch.tensor([[[0.8, 0.2], [0.4, 0.6]]]))
        expected = -(math.log(0.8) + math.log(0.6)) / 2
        loss = self.next_loss(logits, torch.tensor([[0, 1]]))
        assert abs(loss.item() - expected) < 1e-6, "Check the axes and targets."

        vocab = self.batches.data.vocab
        net = self.architecture.build(vocab, self.batches.context)
        x, y = self.batches.draw(self.batches.train_ids)
        with torch.no_grad():
            original, _ = net(x)
        opt = torch.optim.SGD(net.parameters(), lr=0.1)
        before = net.head.weight.detach().clone()
        reported = self.train_step(net, opt, x, y)
        assert math.isclose(reported, self.next_loss(original, y).item(), rel_tol=1e-5), (
            "Return the loss before the update."
        )
        if len(vocab.letters) > 1 and self.architecture.width > 1:
            assert not torch.equal(before, net.head.weight), "Check the gradient and optimiser step."
        print(f"Mean loss {expected:.4f} · update checked")

    @torch.no_grad()
    def score(self, net, validation):
        net.eval()
        x, y = validation
        logits, _ = net(x)
        return self.next_loss(logits, y).item()

    def train(self, steps, vocab, extra_ids=None, track=False):
        """Start afresh. With a second source, alternate entire batches between books."""
        if min(steps, self.learning_rate) <= 0:
            raise ValueError("Use a positive step count and learning rate.")
        net = self.architecture.build(vocab, self.batches.context)
        opt = torch.optim.Adam(net.parameters(), lr=self.learning_rate)
        history = {}
        interval = max(1, steps // 10)
        if track:
            history[0] = self.score(net, self.batches.validation)
        for step in range(1, steps + 1):
            net.train()
            ids = extra_ids if extra_ids is not None and step % 2 == 0 else self.batches.train_ids
            x, y = self.batches.draw(ids)
            self.train_step(net, opt, x, y)
            if track and (step % interval == 0 or step == steps):
                history[step] = self.score(net, self.batches.validation)
        return net.eval(), history

    def fit(self, steps):
        targets = self.batches.batch_size * self.batches.context
        pairs = len(self.batches.train_ids) - 1
        passes = steps * targets / pairs
        print(f"{steps} updates · {passes:.1f} equivalent passes · "
              f"for 20 passes use steps = {math.ceil(20 * pairs / targets)}")
        return self.train(steps, self.batches.data.vocab, track=True)

    def plot_training(self, history):
        bigram_loss = self.batches.bigram_loss
        fig, ax = plt.subplots(figsize=(7, 3.1), layout="constrained")
        ax.plot(list(history), list(history.values()), "o-", color="#155b80", label="Transformer")
        ax.axhline(bigram_loss, color="#b63932", ls="--", label="Bigram")
        ax.set(xlabel="Training updates", ylabel="Mean validation loss")
        if len(history) <= 11:
            ax.set_xticks(list(history))
        ax.legend()
        plt.show()
        for name, loss in [("Bigram", bigram_loss), ("Transformer", history[max(history)])]:
            print(f"{name:12}  loss {loss:.3f}   perplexity {math.exp(loss):.2f}")


# Exercise 4. Use the notebook's own sampling functions throughout.

@torch.no_grad()
def last_logits(model, start):
    ids = model.vocab.encode(start[-model.context:])
    logits, _ = model(ids[None, :])
    return logits[0, -1]


def check_generation(model, data, probabilities, generate):
    tiny = torch.tensor([0., math.log(2)])
    torch.testing.assert_close(probabilities(tiny, 0.5), torch.tensor([0.2, 0.8]))
    prompt = data.train[:model.context + 1]
    best = model.vocab.letters[last_logits(model, prompt).argmax().item()]
    assert generate(model, prompt, 1, None) == prompt + best, "Keep the prompt and use the last logits."
    trial = generate(model, prompt, 4, 1.0)
    assert trial.startswith(prompt) and len(trial) == len(prompt) + 4, "Append exactly four IDs."
    print("Greedy decoding, probabilities and continuation length checked.")


def compare_samples(model, data, generate, start, n=80):
    """Show line breaks as ↵ so four samples fit on four lines."""
    model.vocab.encode(start)
    samples = {"Bigram": data.bigram_sample(start, n)}
    for temperature in [None, 0.7, 1.1]:
        torch.manual_seed(5)
        label = "Greedy" if temperature is None else f"T = {temperature}"
        samples[label] = generate(model, start, n, temperature)
    for label, sample in samples.items():
        print(f"{label:8}", sample.replace("\n", "↵"))


@torch.no_grad()
def plot_attention(model, start):
    excerpt = start[-min(12, model.context):]
    _, attention_map = model(model.vocab.encode(excerpt)[None, :])
    matrix = attention_map[0].cpu().clone()
    future = torch.ones_like(matrix, dtype=torch.bool).triu(1)
    matrix[future] = float("nan")
    ticks = range(len(excerpt))
    labels = [repr(c)[1:-1] if c != " " else "space" for c in excerpt]
    if any(not c.isascii() for c in excerpt):
        labels = [str(i + 1) for i in ticks]
        print(list(zip(labels, excerpt)))
    fig, ax = plt.subplots(figsize=(5.6, 3.8), layout="constrained")
    colors = plt.get_cmap("Blues").with_extremes(bad="#dfe3e8")
    image = ax.imshow(matrix, vmin=0, vmax=1, cmap=colors)
    if len(excerpt) <= 8:
        for i in ticks:
            for j in range(i + 1):
                value = matrix[i, j].item()
                ink = "white" if value > 0.55 else "#14304b"
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", color=ink, fontsize=8)
    ax.set_xticks(ticks, labels, rotation=45 if "space" in labels else 0)
    ax.set_yticks(ticks, labels)
    ax.set(xlabel="Key position", ylabel="Query position")
    fig.colorbar(image, ax=ax, label="Attention weight")
    plt.show()


def complete_line(model, generate, message, temperature=0.65, length=160):
    if not message.strip():
        raise ValueError("Type a few words first.")
    letters = model.vocab.ids
    if "'" not in letters and "’" in letters:
        message = message.replace("'", "’")
    unknown = sorted(set(message) - letters.keys())
    if unknown:
        raise ValueError(f"Replace the unfamiliar characters {unknown} or copy a line from your text.")
    return generate(model, message, length, temperature)


def print_continuation(model, generate, message, temperature):
    try:
        print(complete_line(model, generate, message, temperature))
    except ValueError as error:
        print(error)


def show_chat(model, generate, prompt):
    try:
        import ipywidgets as w
        from IPython.display import display
    except ImportError:
        print("Use the message cell below to write a line without widgets.")
        return

    wide = w.Layout(width="100%")
    message = w.Textarea(value=prompt, rows=4, layout=wide)
    result = w.Textarea(rows=5, disabled=True, layout=wide)
    temp = w.FloatSlider(value=0.65, min=0.25, max=1.5, step=0.05, description="Temperature")
    length = w.IntSlider(value=160, min=40, max=400, step=40, description="Characters")
    send = w.Button(description="Continue", button_style="primary")
    keep = w.Button(description="Keep writing", disabled=True)
    reset = w.Button(description="Reset")

    def clear(_):
        result.value = ""
        keep.disabled = True

    def suggest(_):
        send.disabled = True
        clear(None)
        try:
            full = complete_line(model, generate, message.value, temp.value, length.value)
            result.value = full[len(message.value):]
            keep.disabled = False
        except ValueError as error:
            result.value = str(error)
        finally:
            send.disabled = False

    def restart(_):
        message.value = prompt
        clear(None)

    message.observe(clear, names="value")
    send.on_click(suggest)
    keep.on_click(lambda _: setattr(message, "value", message.value + result.value))
    reset.on_click(restart)
    sliders = w.Box([temp, length], layout=w.Layout(display="flex", flex_flow="row wrap"))
    buttons = w.HBox([send, keep, reset])
    display(w.VBox([
        w.Label("Your text"), message, sliders, buttons, w.Label("Model continuation"), result
    ]))


# Exercise 5. Use the same positions throughout the context experiment.

def context_windows(batches):
    context = batches.context
    rows = batches.held_ids.unfold(0, context + 1, 1)
    indices = torch.linspace(0, len(rows) - 1, min(256, len(rows))).long()
    windows = rows[indices.to(rows.device)]
    lengths = sorted({min(k, context) for k in (1, 4, 12, context)})
    print(len(windows), "targets · history lengths", lengths)
    return windows, lengths


@torch.no_grad()
def check_context(model, windows, lengths, losses):
    assert len(losses) == len(lengths), "Keep one score per length."
    single, _ = model(windows[:, -2:-1])
    reference = F.cross_entropy(single[:, 0], windows[:, -1]).item()
    assert math.isclose(losses[0], reference, rel_tol=1e-5), "Check the target and prediction columns."
    print("One-character comparison checked.")


def plot_peaks(temperatures, peaks):
    assert len(peaks) == len(temperatures), "Store one maximum per temperature."
    assert all(0 < p <= 1 for p in peaks), "Store probabilities between 0 and 1."
    assert all(a + 1e-6 >= b for a, b in zip(peaks, peaks[1:])), "Check the temperature scaling."
    fig, ax = plt.subplots(figsize=(6, 3), layout="constrained")
    ax.plot(temperatures, peaks, "o-", color="#155b80")
    ax.set(xlabel="Temperature", ylabel="Largest probability", xticks=temperatures, ylim=(0, 1))
    plt.show()


# Exercise 6. Reuse the same training step, validation loss and generator.

class BookComparison:
    def __init__(self, trainer, second_file, steps, prompt, generate):
        batches = trainer.batches
        data = batches.data
        path = Path("extra") / second_file
        if not path.is_file():
            path = Path(second_file)  # Colab uploads go beside the notebook.
        if not path.is_file():
            raise FileNotFoundError(f"Put {second_file} in extra/ or upload it in Colab.")
        text = path.read_text(encoding="utf-8-sig")
        if text in data.text:
            raise ValueError("Choose a second source that is separate from the first text.")
        cut = int(0.9 * len(text))
        if min(cut, len(text) - cut) <= batches.context:
            raise ValueError("Use a longer second text so each part has at least one full window.")

        # Append new characters so IDs from the original text remain valid.
        letters = data.vocab.letters + sorted(set(text) - data.vocab.ids.keys())
        self.vocab = Vocabulary(letters, data.vocab.device)
        self.extra_ids = self.vocab.encode(text[:cut])
        ending = text[cut:cut + batches.n_windows * batches.context + 1]
        self.validation = batches.validation_pairs(self.vocab.encode(ending))
        self.trainer = trainer
        self.steps = steps
        self.prompt = prompt
        self.generate = generate
        print(f"{second_file} · {len(self.extra_ids)} training characters · "
              f"{self.validation[1].numel()} validation targets")

    def train(self, mix):
        ids = self.extra_ids if mix else None
        net, _ = self.trainer.train(self.steps, self.vocab, extra_ids=ids)
        return net

    def report(self, net):
        first = self.trainer.score(net, self.trainer.batches.validation)
        second = self.trainer.score(net, self.validation)
        torch.manual_seed(5)
        return first, second, self.generate(net, self.prompt, 160, 0.8)


def check_books(scores):
    assert set(scores) == {False, True}, "Run both training conditions."
    assert all(len(row) == 2 for row in scores.values()), "Save two losses in each row."
    assert all(math.isfinite(x) and x >= 0 for row in scores.values() for x in row), (
        "Check the loss values."
    )
    print("Both training conditions and both validation passages are present.")


# Exercise 7. A small optional dataset of first names.

EXAMPLE_NAMES = """
Ada Adam Adele Adrian Aisha Alan Alba Alex Alexa Alice Alicia Alina Alma Amara Amir Amira
Ana Anika Anna Anya Aria Arjun Arthur Asha Ava Aya Bella Ben Bianca Bruno Carla Carlo
Carmen Clara Daniel Daria David Diego Elena Elisa Eliza Ella Ellen Emilia Emma Erik Eva Felix
Flora Gabriel Hana Hannah Hugo Ida Ines Iris Ivan Jana Jonas Julia Kai Lara Leila Leo
Lena Leon Liam Lina Luca Lucas Lucia Luis Luna Maja Marco Maria Marie Marina Mario Marta
Martin Maya Mia Mila Milan Mina Mira Mona Nadia Naomi Nina Noah Nora Omar Oscar Pavel
Petra Rafael Ravi Rita Rosa Sam Sara Sasha Sofia Sonia Stella Tara Theo Thomas Tina Timur
Tom Vera Victor Viola Yara Yuki Zara Zoe Aaron Amal Arun Benita Cecilia Elias Fatima Greta
""".split()


def check_names(learn_names, finish_name):
    tiny_names = learn_names(["Mara", "Mara", "Mark"])
    assert sorted(tiny_names["ar"]) == ["a", "a", "k"], "Keep every occurrence of each ending."
    assert tiny_names["ra"] == ["$", "$"], "For both copies of Mara, mark the end after ra."
    assert finish_name("Mari", learn_names(["Daria"]), random.Random(5)) == "Maria", "Use the final pair."
    assert finish_name("M", learn_names(["Mara"]), random.Random(5)) == "Mara", "Check both markers."
    assert finish_name("Zz", tiny_names, random.Random(5)) == "Zz", "Stop when the pair is unknown."
    print("The example counts and stopping rules agree.")
