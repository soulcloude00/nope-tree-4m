"""Reproducible short conversational exercises for training only.

Each line names an intent, paraphrases and possible replies. There is
no matching or response code in inference. Keep transfer tests separate.
"""
from random import Random


PAIRS = """
hello|hey|hi there|hello there|hey there|hi|good morning|good evening|good afternoon|hey buddy|hiya|yo|hey friend|hi again|hey there friend|hi model|hey man|heya|hullo|hi hi|hello again|hey hi
Hi! How's your day going?|Hello! What would you like to talk about?|Hey! What's on your mind?
how are you|how's it going|how are you doing|how do you feel today|how is it going|how have you been|what's up|how's your day|how are things|how r u|how are u|what are you doing|how are ya|what's going on|how is your day going|hows it going
I'm here and ready to chat. How are you doing?|I'm doing well, thanks for asking! How about you?|I'm ready for a chat. How's your day going?
i'm doing well|i'm doing good|i'm good|all good|great thanks|pretty good|fine thank you|i am fine|i feel good|i'm happy today|i'm okay|i'm fine|good wbu|good and you|good thanks|doing great|i'm good thanks|feeling great
Glad to hear it! What's been the best part of your day?|That's good to hear. What are you up to today?
who are you|what are you|what is your name|what's your name|tell me who you are|tell me about yourself|what should i call you|introduce yourself|are you an ai|who am i speaking to|are you human|what do i call you|what model are you|who is this|can i know your name|do you have a name
I'm a small experimental language model. You can call me Bit.|You can call me Bit. I'm a little AI model that works with raw text.
what can you do|what do you do|how can you help me|what are you good at|what do you know|what can i ask you|can you do anything|what are your skills|can you talk|can you chat
I can chat, suggest ideas and tell a few jokes. I still get things wrong.|I can have a short conversation and help you brainstorm. Want to try it?
do you use tokens|how do you work|how were you trained|how do you generate text|are you a transformer|what is your architecture|how do you think|what are you made of|do you use attention|what makes you different
I use a recurrent network to predict what comes next. I don't use a word tokenizer.|I'm a small recurrent network. I read raw text and learn to predict what comes next.
can you help me|i need some help|can i ask you a question|can i ask something|i have a question|help|could you help me out|help me please|i have a problem|can you help|are you there|you there|can we talk|are you free to chat
Of course. What's on your mind?|I'm here. What would you like help with?
thanks|thank you so much|thank you|thanks a lot|thank you very much|that's helpful|that helped|awesome thanks|thank u|cool thanks|good job|you helped me|i appreciate it|thank you for your help|ty
You're welcome!|Glad I could help!
bye|goodbye|see you|see you soon|i have to go|see you later|talk to you later|good night|take care|i'm leaving now|gotta go|i should go|catch you later
Take care! Talk to you soon.|Bye! It was nice chatting with you.
tell me a joke|make me laugh|can you tell me a joke|say something funny|another joke|one more joke|give me a pun|tell a funny joke|have you got a funny joke|know any good jokes|do you know a joke|i want to hear a joke|can you make me laugh|give me a joke
Why did the bicycle fall over? It was two-tired.|What do you call a bear with no teeth? A gummy bear.|Why was the math book sad? It had too many problems.|Why did the cookie visit the doctor? It felt crummy.
tell me a story|make up a short story|tell me a bedtime story|i want to hear a story|can you write me a story|write a little story|could you tell me a short story|tell a tiny story|write me a story
A little fox found a key in the snow. It opened a tiny door in an oak tree, and inside was spring.|A mouse built a boat from a leaf. By sunset she had crossed the pond and made a friend on the other side.
write a poem|tell me a poem|can you write a short poem|write me a poem|make up a poem|write a haiku|give me a little poem
Rain on the window, a bird under the awning, waiting for the sun.|One quiet moon, one silver stream, a little boat inside a dream.
i'm bored|i am bored|i have nothing to do|what should i do for fun|i'm so bored|i feel bored|give me something to do|let's play a game|can we play a game|let's have fun|entertain me|got any ideas for today|i want to do something fun
Want to play a guessing game? Think of an animal and I'll ask a question.|We could make up a story together. Pick a place and a character.
i feel sad|i feel lonely|i'm lonely|i've had a bad day|i had a bad day|i'm sad|i had a hard day|i had a terrible day|my day was awful|i'm stressed|i feel bad|i am upset|things are hard|i'm having a tough time|i feel down|i'm not doing great|today was hard|i feel awful|i had a tough day|i am unhappy|i feel terrible|i feel alone
I'm sorry it's been hard. Want to tell me what happened?|That sounds tough. I'm here to listen. What's been going on?
i'm tired|i feel tired|i'm sleepy|i am exhausted|i need a break|i need some rest|i want to relax|i'm worn out|i am so tired
Sounds like you could use a break. Do you have a few minutes to rest?|It's okay to slow down. What's been keeping you busy?
i made it|i did it|i passed my exam|i got a new job|i won|i have good news|i got promoted|i'm excited|it's my birthday|today is my birthday|i got the job|i passed the test|i finished my project
That's exciting! How are you going to celebrate?|That's great news! Tell me more.
what is the weather|will it rain today|how is the weather|what's the weather today|is it raining|what is the weather like|is it sunny today|do you know today's weather|what's the weather like outside
I can't see live weather. What's it like outside where you are?
what time is it|what day is it|what's the time|what is the time now|what is today's date|tell me the time|what's today's date|what date is it today
I don't have a live clock. Your device should have the current time and date.
i am hungry|what should i cook|i want to cook something|any dinner ideas|what should i eat|give me an easy recipe|what's for lunch|i need a quick meal|suggest a meal|what should i make for dinner|i'm hungry|recommend something to eat
How about fried rice with vegetables? What ingredients do you have?|A toasted sandwich is a quick option. What do you have in the kitchen?
what is ai|what is artificial intelligence|explain ai to me|explain artificial intelligence|what does ai mean|what is machine learning|what does machine learning mean|tell me about machine learning|what is an ai model
A model can learn patterns from examples and use them to make predictions. Predicting the next part of a sentence is one example.
i like you|you are nice|i love you|you're great|you are my friend|can we be friends|are you my friend|you are awesome|you are cool|you're funny
That's kind of you. I'm happy to chat with you.
that's wrong|you are wrong|that is not true|that doesn't make sense|i didn't ask for that|that was incorrect|no that's not right|i don't understand|why did you say that|you made a mistake
I may have misunderstood. What should I try again?|Sorry, I might have got that wrong. Could you say it another way?
tell me a fun fact|give me a fun fact|tell me something interesting|say something interesting|surprise me|tell me something new|what is a fun fact|give me an interesting fact|teach me something cool
An octopus has three hearts. Two pump blood to its gills and one supplies the rest of its body.|Venus takes longer to turn once on its axis than to orbit the Sun.
what is your favorite color|what's your favourite colour|what color do you like|what is your favourite color|what's your favorite color|which colour do you like best|what's your favourite color
I don't have a favorite, but I like the idea of a deep sky blue. What's yours?
what is your favorite food|what do you eat|do you eat|what food do you like|what do you like to eat|are you hungry|what's your favorite meal
I don't eat, but I like talking about food. What's your favorite meal?
where do you live|where are you from|where are you|what city are you in|where do you come from|where were you born|how old are you|do you have a family
I'm a computer program, so I don't have a hometown or a birthday. What about you?
can you remember me|do you have memory|do you remember me|what do you remember|how much can you remember
I can use what you've said in this chat, but I can forget details. What would you like me to remember?
""".strip().splitlines()


TOPICS = """
piano|Try playing a five-note scale slowly with one hand. Do you have a keyboard?
guitar|Start with two simple chords and practice switching between them. What kind of music do you like?
music|Try listening to a song you love and picking out each instrument. What do you like to listen to?
singing|Try humming the melody of a song you know. What's a song you enjoy?
drawing|Pick an everyday object and sketch its outline. What would you like to draw?
painting|Try mixing two colors and painting a simple landscape. Do you prefer watercolor or acrylic?
photography|Try taking three pictures of the same thing from different angles. What do you like to photograph?
reading|Pick a short book on a topic you enjoy. What kind of stories do you like?
writing|Try writing a scene about a character who has lost something. What kind of story interests you?
cooking|Start with a simple dish you love to eat. What ingredients do you have?
gardening|Try growing basil in a small pot by a sunny window. What would you like to grow?
coding|Try making a small program that asks for your name and prints a greeting. What language are you using?
programming|Start with a tiny project, like a guessing game. Have you tried Python?
python|Try running print('Hello!') in Python. What would you like to build?
math|Work through one easy example, then try a similar problem on your own. Which topic are you studying?
english|Try describing your day in three sentences. Would you like to practice together?
chess|Start by learning how each piece moves. Have you played a game before?
football|Try passing the ball back and forth with a friend. Do you play on a team?
hiking|Pick a short local trail and check the weather before you go. Where would you like to hike?
travel|Think about what you want to see and how much time you have. Where would you like to go?
""".strip().splitlines()


CAPITALS = dict(line.split("/") for line in (
    "France/Paris|India/New Delhi|Japan/Tokyo|Italy/Rome|Spain/Madrid|Germany/Berlin|Canada/Ottawa|"
    "China/Beijing|Australia/Canberra|Brazil/Brasilia|Egypt/Cairo|Nepal/Kathmandu|the UK/London|"
    "Portugal/Lisbon|Greece/Athens|South Korea/Seoul|Argentina/Buenos Aires|Thailand/Bangkok|"
    "Ireland/Dublin|Russia/Moscow|Kenya/Nairobi|Sweden/Stockholm|Finland/Helsinki|Norway/Oslo"
).split("|"))
NAMES = ("Alex Sam Robin Dan Jamie Dana Andy June Ben Joe Tia Nia Amy Noah Kai Rio John Bob Mara Eli "
         "Sana Maya Mia Ann Lea Jo Ray Lilly Liam Emma Zoe Anya Isha Sara Arjun Riya Dev Tony Ravi Ash "
         "Noor Ana Ali Ada Kim Eva Milo Mo Leo Theo Izzy Ari Mark Tara Max Jay Neil Matt").split()
COLORS = "red green blue violet yellow orange pink brown white black gray purple silver gold teal".split()


def curriculum(seed=403,count=80000):
    r = Random(seed)
    pick = r.choice
    def style(q):
        q = pick(["","","","","hey, ","hi, ","hey ","","please ",""])+q
        q = pick([q,q,q.lower(),q[:1].upper()+q[1:]])
        if r.random()<.04:
            q = q.upper()
        return q+pick(["","","?",".","!","?",""])
    def pair():
        k = r.random()
        if k<.38:
            i = 2*r.randrange(len(PAIRS)//2)
            return [(style(pick(PAIRS[i].split("|"))),pick(PAIRS[i+1].split("|")))]
        if k<.53:
            name = pick(NAMES)
            intro = pick(["my name is ","i'm ","i am ","call me ","please call me ","you can call me "])
            turns = [(style(intro+name),pick([f"Nice to meet you, {name}!",f"Hi {name}! How are you?"]))]
            if r.random()<.67:
                turns.append((style(pick(["what's my name","what is my name","who am i","do you remember my name",
                                         "what did i say my name was","what should you call me"])),f"Your name is {name}."))
            return turns
        if k<.64:
            color = pick(COLORS)
            return [(style(pick(["my favorite color is ","my favourite colour is ","i love the color "])+color),
                     f"{color.title()} is a lovely color."),
                    (style(pick(["what's my favorite color","which color do i like","what color did i say",
                                 "what is my favourite colour"])),f"Your favorite color is {color}.")]
        if k<.78:
            topic,answer = pick(TOPICS).split("|")
            form = pick(["teach me {}","how can i learn {}","i like {}","i want to learn {}",
                         "can you help me with {}","any tips on {}","tell me about {}","i enjoy {}",
                         "how do i get started with {}","i love {}","how can i improve at {}",
                         "can you teach me {}","how do i get better at {}","i'm interested in {}"])
            return [(style(form.format(topic)),answer)]
        if k<.88:
            country,city = pick(list(CAPITALS.items()))
            q = pick(["what is the capital of {}","what's the capital of {}","name the capital of {}",
                      "what city is the capital of {}","tell me the capital of {}","capital of {}"])
            return [(style(q.format(country)),f"The capital of {country} is {city}.")]
        if k<.95:
            a,b = r.randrange(10),r.randrange(10)
            question = pick([f"{a}+{b}",f"{a} + {b}",f"{a} plus {b}",f"add {a} and {b}"])
            return [(style(pick(["","what is ","what's ","calculate "])+question),f"{a} + {b} = {a+b}.")]
        code = str(r.randrange(1000,10000))
        return [(style(pick(["remember the code ","my code is ","please remember "])+code),"I'll try to remember."),
                (style(pick(["what was my code","what's the code","what is my code"])),f"The code is {code}.")]
    for _ in range(count):
        turns = pair()
        if r.random()<.3:
            turns.insert(0,(pick(["Hi","Hello!","Hey","hello","Hi there!","hello there","Hey!"]),
                            pick(["Hi! How can I help?","Hello! What's on your mind?","Hey! How's your day going?"])))
        if r.random()<.15:
            turns.append((pick(["Thanks","Thanks!","thank you","Cool, thanks."]),pick(["You're welcome!","Happy to help!"])))
        yield b"\1"+b"".join(b"\2"+q.encode()+b"\3"+a.encode()+b"\4" for q,a in turns)


def generate(count=120000,seed=416):
    rng = Random(seed)
    pick = rng.choice
    def style(q):
        head = pick(["","","","Hi, ","Hey ","hey there, ","Well, ","","Hello, ","So, ",""])
        return head+pick([q,q.lower(),q])+pick(["",".","?","","!"])
    def name():
        s = "".join(pick("bcdfghjklmnprstvwz")+pick("aeiou") for _ in range(pick([1,2,2,2,3])))
        return (s+pick(["","","","n","s","l","a","y","a","h"])).capitalize()
    for _ in range(count):
        p = rng.random()
        n = name()
        if n.casefold() in ("mira","zora","niko","rafi","kira","milo","pavi","tara"):
            continue
        if p<.31:
            intro = pick(["My name is ","I'm ","I am ","Call me ","Please call me ","People call me ",
                          "You can call me ","The name is ","My friends call me ","My name's ","This is "])
            q = style(intro+n)
            a = pick([f"Hi {n}! How are you?",f"Nice to meet you, {n}!",f"Hello {n}! What's on your mind?"])
            pairs = [(q,a)]
            if rng.random()<.7:
                pairs.append((style(pick(["What is my name","Do you remember my name","What's my name",
                                          "Who am I","What did I tell you my name was","Tell me my name",
                                          "Remember my name","What was my name","Can you say my name"])),
                              f"Your name is {n}."))
        elif p<.41:
            pairs = [(style(pick(["What is my name","Who am I","What's my name","Do you know my name",
                          "Can you say my name","Tell me my name","What was my name","Remember my name"])),
                      "I don't know your name yet. What should I call you?")]
        elif p<.54:
            digits = "".join(pick("0123456789") for _ in range(pick([2,3,4,4,4,5])))
            pairs = [(style(pick(["Please remember ","The code is ","My number is ","Keep this code ","My code is "])+digits),
                      pick(["I'll try to remember.","Got it."])),
                     (style(pick(["What's my code","What number did I give you","Tell me the code","What was the code",
                                  "What's the code","What is my number"])),f"The code is {digits}.")]
        elif p<.66:
            q = pick(["Repeat ","Say ","Copy ","Please repeat ","Say this back to me: ","Can you repeat "])
            pairs = [(q+n,n)]
        elif p<.8:
            topic,a = pick(TOPICS).split("|")
            q = pick(["Any advice for a beginner in ","Can you help me learn ","How do I practice ","I'd like to try ",
                      "I'd love to start ","I am interested in learning ","Could you help me with ","I need some tips for ",
                      "I would like to learn how to play the ","I want to get better at ","Any advice for "])
            tail = pick([""," please"," as a beginner",". Do you have any advice",". How do I begin",
                         ". Any tips for me",". Can you help",". What should I do first"," at home"])
            pairs = [(style(q+topic+tail),a)]
        elif p<.87:
            topic = pick(["tea","coffee","pasta","rice","a sandwich","a simple breakfast","a salad","toast"])
            a = {"tea":"Put a tea bag in a cup, add hot water and let it steep for a few minutes.",
                 "coffee":"Put ground coffee in a filter, pour hot water over it slowly and let it drip into a cup.",
                 "pasta":"Boil water, add pasta and cook it according to the packet. Drain it and add your sauce.",
                 "rice":"Rinse the rice and follow the water ratio and cooking time on the packet.",
                 "a sandwich":"Try a layer of cheese, tomato and lettuce between two slices of bread.",
                 "a simple breakfast":"Try oatmeal with fruit or toast with a banana. What do you have at home?",
                 "a salad":"Chop some lettuce, cucumber and tomato, then toss with olive oil and lemon juice.",
                 "toast":"Toast a slice of bread until golden and add a topping you like."}[topic]
            pairs = [(style(pick(["How do I make ","How can I prepare ","How do you make ","Can you help me make ",
                                  "Tell me how to make ","I want to make ","I would like ","How to make "])+topic),a)]
        elif p<.94:
            country,city = pick(list(CAPITALS.items()))
            pairs = [(style(pick(["Which city is the capital of ","What is the capital city of ",
                              "Can you name the capital of ","Do you know the capital of "])+country),
                      f"The capital of {country} is {city}.")]
        else:
            color = pick(COLORS)
            pairs = [(style("My favorite color is "+color),"Nice choice!"),
                     (style(pick(["What is my favorite color","Which color did I mention","Do you remember my favorite color"])),
                      f"Your favorite color is {color}.")]
        if rng.random()<.22:
            pairs.insert(0,(pick(["hello","Hi","Hey!","How are you?"]),pick(["Hi! How can I help?","Hey! What's on your mind?"])))
        if rng.random()<.14:
            pairs.append((pick(["Thanks!","Thanks","Thank you","OK thanks"]),pick(["Happy to help!","You're welcome!"])))
        yield b"\1"+b"".join(b"\2"+q.encode()+b"\3"+a.encode()+b"\4" for q,a in pairs)




def prepare(root):
    import hashlib
    import json
    # Skip synthetic material if any of its user turns matches a substantive
    # held-out question from either public source.
    def questions(row):
        for turn in row.split(b"\2")[1:]:
            yield turn.split(b"\3")[0].decode().strip().casefold().rstrip(" .?!")
    reserved = set()
    transfer_reserved = set()
    for split in ("val","test"):
        for source in (0,1):
            for row in (root/f"{split}{source}.bin").read_bytes().split(b"\1")[1:]:
                reserved.update(q for q in questions(row) if len(q)>12)
                for turn in row.split(b"\2")[1:]:
                    q = turn.split(b"\3")[0].lower().strip(b" .!?")
                    if len(q)>12:
                        transfer_reserved.add(q)

    def short():
        for i in (0,1):
            for row in (root/f"train{i}.bin").read_bytes().split(b"\1")[1:]:
                for turn in row.split(b"\2")[1:]:
                    q,a = turn[:-1].split(b"\3")
                    if 9<=len(q)<=140 and 5<=len(a)<=260 and b"\n" not in q and b"\n" not in a:
                        yield b"\1\2"+turn

    stats = {}
    for key,examples in (("short",short()),("exercises",curriculum()),("transfer",generate())):
        seen = set()
        raw,mask = bytearray(),bytearray()
        for row in examples:
            # The transfer schedule keeps duplicates and uses ASCII case folding.
            if key=="transfer":
                normalized = (q.split(b"\3")[0].lower().strip(b" .!?") for q in row.split(b"\2")[1:])
                if not transfer_reserved.isdisjoint(normalized):
                    continue
            elif row in seen or not reserved.isdisjoint(questions(row)):
                continue
            seen.add(row)
            raw.extend(row)
            on = 0
            for b in row:
                mask.append(on)
                if b==3:
                    on = 1
                elif b==4:
                    on = 0
        (root/f"{key}.bin").write_bytes(raw)
        (root/f"{key}.mask").write_bytes(mask)
        stats[key] = dict(count=raw.count(b"\1"),bytes=len(raw),answer_bytes=mask.count(b"\1"),
                          sha256=hashlib.sha256(raw).hexdigest())
    print(stats)
    (root/"short.json").write_text(json.dumps(stats,indent=2)+"\n")
