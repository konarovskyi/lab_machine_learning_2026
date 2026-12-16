# Machine learning labs

**Contemporary Machine Learning in Theory and Practice, WS26/27**

## Before your first lab

1. Follow the [setup guide](setup/README.md) for local Python, MIN JupyterHub,
   Google Colab, or Nix.
2. Run the [setup notebook](setup/check_setup.ipynb). Check that you see the
   success message and the plot and can save and reopen your copy.
3. Before starting a lab, get the latest files and copy its whole folder into
   `my-work/`. The [Git guide](setup/git.md) shows how to keep your answers
   when you download updates. On Colab, save your completed notebook to Drive
   or download it before closing the session.

## Lab 1 · First steps with PyTorch

Open the [Lab 1 notebook](lab_01/lab_01.ipynb) in your working copy.
Start with tensors, generate noisy data, and train a small neural network
to fit a curve. The examples run on the CPU and assume no previous experience
with PyTorch or NumPy. Before running each example, predict the result and
compare it with the output. The tutorial and homework are in the same notebook.

## Lab 2 · Recognising handwritten digits

Choose **one** notebook. Both use the same MNIST data and homework. You write
the model and evaluation code using a supplied training routine.

- [Guided notebook](lab_02/lab_02_guided.ipynb) — work through smaller steps with examples and hints.
- [Independent notebook](lab_02/lab_02_independent.ipynb) — decide how to implement more of the model and evaluation yourself.

Read the preparation section in your chosen notebook a few days before class.
Keep [the helper file](lab_02/lab_02_support.py) beside the notebook. On Colab,
upload it to the runtime. For homework, design a second network and investigate
how small changes to a digit image affect its prediction.
Both notebooks run on the CPU and can use a CUDA GPU if one is available.

In Exercise 6 you can draw your own digit, load an image, or use a supplied
example. If an import or the drawing canvas fails, see the
[Lab 2 troubleshooting guide](setup/troubleshooting.md#lab-2-libraries-and-the-drawing-canvas).

The Lab 2 submission deadline has passed. You can now review the worked solutions.

- [Tutorial solutions](lab_02/lab_02_tutorial_solutions.ipynb) cover Exercises 1–4 and 6 with step-by-step explanations and saved outputs.
- [Complete reference solution](lab_02/lab_02_independent_solutions.ipynb) covers all seven exercises, including the homework.

## Lab 3 · Training a classifier

Choose **one** notebook.

- [Beginner notebook · Concentric rings](lab_03/lab_03_beginner.ipynb) — classify a point from its two coordinates. Train a linear classifier and a neural network with one hidden layer, then plot how each separates the inner and outer rings. The notebook generates its own data and runs on the CPU.
- [MNIST notebook · Training a digit recogniser](lab_03/lab_03.ipynb) — build a network for handwritten digits, follow one gradient update, write the training loop, and compare optimizers and architectures. Allow time to download MNIST if you do not already have it.

## Lab 4 · Which bends should a curve keep?

Choose **one** notebook. Both use the same 17 noisy observations. You will
fit curves and use fresh validation data to decide which bends help prediction.

- [Beginner notebook](lab_04/lab_04_beginner.ipynb) — build a curve one bend at a time, program one weight update, and compare three penalty strengths.
- [Standard notebook](lab_04/lab_04.ipynb) — construct an interpolating curve, implement the full training loop, and compare six penalty strengths.

Both notebooks generate their own data and run on CPU in the course environment.
Exercises 1–4 are for class and Exercise 5 is homework.

## Lab 5 · Can a transformer write a play?

Choose **one** notebook. Start with a bigram model that predicts the next
character from the last one. Then train a small decoder-only transformer
and type a line for it to continue. Try different temperatures in the
writing box or use the plain text cell. The **Training settings** cell
lets you change the context length, model size and number of updates.

- [Beginner notebook](lab_05/lab_05_beginner.ipynb) — compute attention weights with guidance and sample the next character.
- [Standard notebook](lab_05/lab_05.ipynb) — implement causal self-attention and the transformer's forward pass.

Copy the whole `lab_05/` folder. Keep [`lab_05_support.py`](lab_05/lab_05_support.py)
beside your notebook. The `data/` folder contains [*Romeo and Juliet*](lab_05/data/romeo_and_juliet.txt).
You can add your own UTF-8 `.txt` files or replace the play with them.
On Colab, follow **Start here** to upload the helper and your training text
before the first import.
Both notebooks run on the CPU and can use a CUDA GPU if available.
Exercises 1–4 are for class. Exercises 5 and 6 are homework. For Exercise 6,
keep the [first chapter of *Alice’s Adventures in Wonderland*](lab_05/extra/alice_chapter_1.txt)
or your own second text in `extra/`, separate from `data/`.
Exercise 7 is an optional project on completing first names. You can skip it entirely.

## Saving and submitting your work

Work through the exercises in your own notebook copy. Write your explanations
next to the code and plots. In a Markdown cell, use `$...$` for a short formula
or put `$$` on separate lines around a displayed formula. Press **Shift+Enter**
to render the cell.

Submit one completed `.ipynb` per lab with the requested code, outputs, and
written answers. You may work in groups of up to four. The teaching team gives
feedback on your work. See Moodle for the deadline and submission instructions.
