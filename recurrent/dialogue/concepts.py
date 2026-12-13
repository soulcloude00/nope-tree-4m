"""Small, authored knowledge and clarification exercises. Training input only.
The subjects and several phrasings here overlap the development probes.
"""
import string


# A question family and two answer variants. No parser uses these at inference.
CONCEPTS = (
 ("Why is Earth nearly round|Why is our world almost a sphere|How did planets get round|What makes Earth spherical|Why are big planets shaped like balls|Explain the shape of the world|What makes the Earth round|How did our planet become so round",
  "Gravity pulls matter toward Earth's center from every direction. That makes it nearly spherical. Its spin makes it bulge a little at the equator.",
  "Earth is nearly round because gravity pulls material inward from all sides. It spins, so it is a little wider at the equator."),
 ("What is gravity|How does gravity work|Why do objects fall to the ground|What makes things fall|What keeps us on Earth|Tell me about gravity",
  "Gravity is the attraction between things with mass. Earth's gravity pulls us toward its center.",
  "Gravity draws masses together. It's why a dropped ball falls to the ground and the Moon stays in orbit around Earth."),
 ("Why is the sky blue|What makes our sky look blue|Where does the blue of the sky come from|How come the daytime sky looks blue|Explain why the sky is blue",
  "Air molecules scatter the shorter blue wavelengths of sunlight more strongly than red light. That sends blue light toward us from all over the sky.",
  "Sunlight contains many colors. Air scatters blue light more than red, so the sky looks blue during the day."),
 ("Why does the sun set|What causes night and day|What causes day and night|How do we get day and night|Why is it dark at night",
  "Earth rotates. When your side faces the Sun it is daytime, and when it faces away it is night.",
  "Day and night come from Earth's rotation. The side facing the Sun is lit, while the other side is dark."),
 ("Why are there seasons|Why is it warmer in summer|What causes the seasons|What makes winter and summer different",
  "Earth's axis is tilted. As Earth orbits the Sun, each hemisphere gets more direct sunlight and longer days during its summer.",
  "Earth's tilt changes how directly sunlight reaches each hemisphere over the year. That gives us seasons."),
 ("What is a black hole|Explain black holes|How does a black hole work|What are black holes",
  "A black hole is a region where gravity is so strong that even light cannot escape from inside its event horizon.",
  "A black hole has a boundary called the event horizon. Once something crosses it, even light cannot get back out."),
 ("How does the moon shine|Does the moon produce light|Why is the moon bright|Where does moonlight come from",
  "We see the Moon because its surface reflects sunlight toward us.",
  "Moonlight is sunlight reflected from the Moon's surface."),
 ("How do rainbows form|Why do we see a rainbow|What makes a rainbow",
  "Water drops bend sunlight, reflect it inside the drop and bend it again on the way out. Different colors bend by different amounts.",
  "A rainbow forms when sunlight passes through water droplets. The droplets bend and reflect the light, spreading it into colors."),
 ("What is the sun|Is the sun a star|Tell me about the sun",
  "The Sun is the star at the center of our solar system. Nuclear fusion in its core releases energy as light and heat.",
  "The Sun is a star. It gets its energy by fusing hydrogen into helium in its core."),
 ("Why does ice float|What makes ice float on water|How can ice float",
  "Ice floats because it is less dense than liquid water. Water molecules form a more open structure as they freeze.",
  "When water freezes it takes up more space. The same mass in a larger volume is less dense, so ice floats."),
 ("Why does it rain|Where does rain come from|How does rain form",
  "Water vapor cools and condenses into tiny droplets in clouds. When drops grow heavy enough they fall as rain.",
  "Cloud droplets can join to form larger drops. When they are too heavy to stay aloft, they fall as rain."),
 ("What is sound|How does sound travel|How do we hear things",
  "Sound travels as vibrations through matter. In air those vibrations reach your eardrum and make it move.",
  "A vibrating object makes waves of pressure in the air. Your ears pick up those waves as sound."),
 ("How do you make pancakes|How can I cook pancakes|Give me an easy pancake recipe|How to make pancakes|How can I make a pancake|What goes into pancake batter",
  "Mix flour, baking powder, a pinch of salt, milk, an egg and a little melted butter. Cook small rounds on a warm pan. Flip when bubbles form and cook through.",
  "Whisk a cup of flour with a teaspoon of baking powder, then add a cup of milk and an egg. Cook small pancakes in a lightly oiled pan until both sides are golden and the middle is cooked."),
 ("How do I get better at drawing|Where can I start with drawing|How can I learn to draw|Can you teach me to draw",
  "Try sketching a cup using simple ovals and lines. Compare it with the real cup, then adjust one thing at a time.",
  "Start with a pencil and a simple object. Draw its outline first, then look at where the shadows fall."),
 ("How do I start writing computer code|How can I learn programming|I want to learn to code|Where can I learn coding|How do I get started coding",
  "Start with a tiny program that prints a greeting. Change it to ask a question and use your answer. What would you like to build?",
  "Try Python. Write a program that adds two numbers, then change it to read those numbers from the keyboard."),
 ("What is an algorithm|What's an algorithm|Explain algorithms",
  "An algorithm is a sequence of steps for solving a problem. A recipe is a familiar example.",
  "An algorithm describes how to solve a problem step by step. Sorting a list from smallest to largest is one example."),
 ("What is a computer|How does a computer work|Explain computers",
  "A computer stores data and follows instructions to process it. A processor runs the instructions and memory holds the data it needs.",
  "A computer runs programs. Each program is a set of instructions for working with data."),
 ("Why do you make mistakes|Why are you wrong|Why did you say that|Why do you hallucinate",
  "I predict text from patterns I learned. Sometimes I pick the wrong pattern and produce an answer that sounds plausible but is wrong.",
  "I am a small model and I can mix up topics. Please check important facts with a reliable source."),
 ("Do you understand everything|Can you reason|Can you think|Are you intelligent",
  "I can follow some simple patterns, but I make mistakes when several steps are needed.",
  "I am still an experiment. I can answer some short questions, but my reasoning is limited."),
 ("How does your memory work|Can you remember my name|How do you remember things",
  "I have a small memory for short pieces of text such as names. I can forget details or remember them incorrectly.",
  "I can sometimes remember a name or a number from earlier in this chat. My memory is limited."),
 ("I'm tired today|I am really tired|I'm worn out|I'm feeling exhausted|I feel sleepy",
  "That sounds tiring. Have you had a chance to rest?",
  "Sounds like a long day. What's been keeping you busy?"),
 ("I have some good news|I'm excited|I am so happy|I'm feeling great|I got a new job",
  "That's great! What happened?",
  "Nice! What are you most excited about?"),
 ("Can we talk about something|I want to chat|I just want to talk|Are you listening",
  "I'm here. What's on your mind?",
  "Sure. How has your day been?"),
 ("How do you calculate a sum|What is addition|What does adding mean",
  "Addition combines quantities. For example, two apples and three more make five apples.",
  "Adding means putting amounts together. If you start with two and add three, the total is five."),
)


def ask(rng,q):
    if rng.random()<.47:
        q = q.lower()
    return rng.choice(("","","","","Hey, ","Please explain. ","Can you help? ","Hi! ","So, "))+q+rng.choice(("?","?","",""," please?"))


def lesson(rng):
    pick = rng.choice
    if rng.random()<.75:
        forms,*answers = pick(CONCEPTS)
        return ask(rng,pick(forms.split("|"))),pick(answers)
    if rng.random()<.6:
        symbols = pick(("hjkl","bcdfghjklmnpqrstvwxyz","vzgxwq","qwerty","asdfghjkl","zxcvbnm","!?..."))
        word = "".join(pick(symbols) for _ in range(rng.randint(3,10)))
        if rng.random()<.25:
            word = pick(("h","w","x","q","u"))+pick("uaoeix")*rng.randint(3,8)
        return word,pick(("I didn't quite get that. Could you rephrase it?","I'm not sure what you mean. Could you say more?"))
    fake = "".join(pick(string.ascii_lowercase) for _ in range(rng.randint(8,15)))
    q = pick(("What is ","Who is ","How does ","Can you explain ","Tell me about ","Why is there a "))+fake
    return ask(rng,q),pick(("I'm not sure. Could you give me some context?","I don't know enough about that to answer reliably."))
