"""A synthetic corpus written with the fifty words of Green Eggs and Ham by Dr.Seuss (the word list, not the text), one topic per story.

In every story Sam offers a dish, the narrator refuses, and in most stories ends up trying it. Each story draws one topic and says
where or with whom the eating happens only with the words of this topic, so a story on another topic is a natural prompt which does
not contain them. Tokens: the 50 words, the punctuation . , ? ! and EOS between stories, V = 55.
"""
import numpy as np

WORDS = ("a am and anywhere are be boat box car could dark do eat eggs fox goat good green ham here house i if in let like "
         "may me mouse not on or rain sam say see so thank that the them there they train tree try will with would you").split()
VOCAB = WORDS + [".", ",", "?", "!", "EOS"]
PLACES = {"vehicles": ["in a car", "on a boat", "on a train"],      # where or with whom, one list per topic
          "shelters": ["in a box", "in a house", "in a tree"],
          "weather": ["in the dark", "in the rain"],
          "animals": ["with a fox", "with a goat", "with a mouse"]}
TOPICS = {name: [p.split()[-1] for p in places] for name, places in PLACES.items()}   # the nouns of each topic

# sentence templates: {X} and {X2} are places of the topic, {F} the dish
FOODS = ["green eggs and ham", "eggs and ham", "green eggs", "ham", "the eggs", "the green ham"]
OPENING = ["sam and i are here , {X} .", "here i am , {X} .", "there they are , sam and i , {X} .", "i am {X} . sam , are you here ?"]
ASK = ["would you eat {F} {X} ?", "would you like {F} {X} ?", "could you eat them {X} ?", "will you try them {X} ?", "do you like {F} ?",
       "you could eat them {X} . you could try them {X2} .", "try them , try them {X} .", "{X} ? {X2} ? would you , could you ?",
       "if you try them {X} , you may like them .", "say , would you eat them {X} or {X2} ?", "may i see you try them {X} ?",
       "here they are , {X} . eat them , eat them .", "let me see you eat {F} {X} .", "{F} , {X} . would you ?"]
REFUSE = ["i would not eat them {X} .", "i could not , would not , {X} .", "not {X} . not {X2} . not anywhere .", "i do not like {F} , sam .",
          "i do not like them {X} or {X2} .", "let me be , sam . i will not try them .", "i would not , could not , {X} .", "you say so . i do not .",
          "i will not eat them {X} . i will not eat them {X2} .", "not {X} . let me be ."]
INSIST = ["you do not like them . so you say . try them and you may .", "eat them {X} ! you may see that they are good .",
          "they are good , so good . try them {X} .", "would you , could you , {X} ? try them ! try them !", "you may like them {X} ."]
ACCEPT = ["sam , if you will let me be , i will try them .", "i will try them . i will try them {X} .", "say ! i like {F} ! i do ! i like them , sam !",
          "i would eat them {X} . i would eat them {X2} .", "they are so good , so good . i will eat them anywhere .", "thank you , thank you , sam . i like {F} .",
          "i will eat them here and there . i will eat them anywhere .", "i do like them {X} . i do like them {X2} !"]
CLOSE_NO = ["let me be , sam . i do not like them , not here , not there , not anywhere .", "i will not try them . i will not . so let me be ."]
CLOSE_YES = ["thank you , sam . they are good , {X} and {X2} .", "i like green eggs and ham . thank you , thank you , sam ."]


def story(rng):
    """One story: its words, ending with EOS, and the index of its topic."""
    topic = int(rng.integers(len(PLACES)))
    places, dish = list(PLACES.values())[topic], rng.choice(FOODS)
    fill = lambda s: s.format(X=rng.choice(places), X2=rng.choice(places), F=dish)
    accept = rng.random() < 0.6                                   # does the narrator end up trying the dish?
    n = int(rng.integers(4, 12))                                  # number of offers
    turn = int(rng.integers(n // 2, n)) if accept else n + 1      # the offer from which he accepts
    lines = [fill(rng.choice(OPENING))]
    for i in range(n):
        lines.append(fill(rng.choice(ASK)))
        lines.append(fill(rng.choice(ACCEPT)) if i >= turn else fill(rng.choice(REFUSE)))
        if rng.random() < 0.3 and i < turn:
            lines.append(fill(rng.choice(INSIST)))
    lines.append(fill(rng.choice(CLOSE_YES)) if accept else fill(rng.choice(CLOSE_NO)))
    return " ".join(lines).split() + ["EOS"], topic


def make_corpus(stories=20000, seed=0):
    """The corpus as one stream of token ids, the offsets of the stories in it, and the topic of each story."""
    rng = np.random.default_rng(seed)
    texts, topics = zip(*(story(rng) for _ in range(stories)))
    ids = {t: i for i, t in enumerate(VOCAB)}
    stream = np.array([ids[t] for text in texts for t in text], dtype=np.int64)
    offsets = np.cumsum([0] + [len(text) for text in texts])
    return stream, offsets, np.array(topics)
