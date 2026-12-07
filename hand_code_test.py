import pandas as pd
import spacy as sp
from spacy.matcher import Matcher, PhraseMatcher
import os

os.chdir("Artificial-Intelligence-in-Scientific-Research")
nlp = sp.load("en_core_web_md")
#df = pd.read_csv("abstracts_600.csv")
df = pd.read_csv("abstracts_cleaned.csv")

abstracts = df["abstract"]
print(df["abstract"][41]) 

#hand-coded frame: l = loss; g = gain; n = neutral; m = mixed
frame = ["l", "m", "g", "n", 
         "g", "g", "g", "g",
         "l", "l", "g", "l",
         "n", "n", "g", "n",
         "n", "n", "n", "g",
         "g", "g", "g", "m", 
         "n", "n", "n", "n", 
         "n", "n", "n", "m", 
         "l", "g", "g", "m", 
         "g", "m", "g", "n", 
         "m", "m", "n", "g"
         ]

#describe the topic in a short phrase
TOPIC = ["gender differences and AI anxiety", "AI and worker's health and well-being", "AI and knowledge economy", "guideline for transparency in AI reporting", 
         "lit review on AI application in Sustainable Development Goals", " use of AI LLM in diagnostic dialogue vs physician-patient dialogue", "comprehensive survey on the role of data-centric AI", "AI enhance peer assessment",
         "ethical use of AI and GenAI in academic research", "competition policiy implications of AI", "AI literacy for nurses", "relationship between AI acceptance and AI anxiety",
         "review research on artificial intelligence of things (AIoT)", "foundational technologies of AI", "use of AI and learning the Qur'an", "how AI affect skill premium",
         "interpersonal, psychological implications of AI by MIRA theoretical framework", "is conscious AI possible?", "can AI be creative?", "leadership on relation between human intelligence and AI",
         "how AI helps biomedical research", "review research on AI-based tech in entrepreneurial practice", "AI in augment Intelligent Transportation System (ITS)", "AI and cybersecurity", 
         "organization perspective on managing with AI", "AI and ITS", "review and conceptual model for responsible AI governance", "anthropological analysis of AI impact", 
         "review integration of AI in project management practices", "guidelines on AI in healthcare and scientific reporting", "collective intelligence and AI, philosophical", "impact, implications and trends of AI", 
         "applications of AI in public administration", "AI in corporate governance","AI in academic learning", "discussing about AI", 
         "use of AI and innovation capabilities in enterprises", "symposium on AI", "application of AI in precision oncology", "review concept-based eXplainable AI", 
         "comprehensive analysis of concept of AI", "AI and cybersecurity", "integration of AI with nanogenerators", "AI and business intelligence"
         ]

LOSS_WORDS = ["inequality", "anxiety", "negative", "risk", "concerns", "challenge"]
LOSS_PHRASES = ["ethical concern"]

GAIN_WORDS = ["benefit", "enhance", "empower", "beneficial", "augment", "accelerate", "strengthen", "efficient", "elevate", "success", "opportunity", "improve"]
GAIN_PHRASES = ["potential to advance", "increase accessibility and quality of care", "great success", "profound impact", "help the process", "create new opportunities", "offer unparalleled"]

IGNORE_PHRASES = [""]


df44 = df.iloc[0:44]
df44["hand_code_frame"] = frame
df44["topic_description"] = TOPIC

df44.to_csv("abstracts_hand_code.csv", index = False)