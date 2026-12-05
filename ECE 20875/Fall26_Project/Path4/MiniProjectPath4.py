#MiniProjectPath4
import json
import os
import re
import requests
import numpy as np
import pandas as pd
#from sklearn.feature_extraction.text import TfidfVectorizer
#from sentence_transformers import SentenceTransformer


#Load data: field descriptions in README-wands-catalog.pdf
catalog = pd.read_csv('catalog.csv')
queries = pd.read_csv('queries.csv')
labels = pd.read_csv('labels.csv')
E = np.load('E_catalog.npy')    #shape (100, 26087) vector dim x vocab length
with open('vocabulary_catalog.json') as f:
  vocabulary = json.load(f)     #vocabulary[j] is the word in column j of E


EXAMPLE_QUERIES = ["beds that have leds",
                   "love seat wide faux leather tuxedo arm sofa",
                   "jennie tufted upholstered low profile platform bed"]

product_ids = catalog['product_id'].tolist()
product_texts = (catalog['name'] + ' ' + catalog['description'].fillna('')).tolist()


#Part 1
def tokenize(text):
  #given a string, return a list of its tokens which are lowercase letters and digits, with everything else acting as a separator
  #Example: tokenize("Sofa, 84-Inch!") returns ['sofa', '84', 'inch']
  pass
  #return tokens

product_tokens = None    #built once so search_overlap only needs to tokenize the query

def search_overlap(query, k=10):
  #Every product is scored by the number of distinct words it shares with the query, using name+description. Ties are broken by product_id
  #get unique tokens of the query and of each product text
  #compare tokens in query with those in the catalog products: highest score first, then smallest product_id (pid)
  pass
  #return [(pid, score), ...] for the top k

def first_exact_rank(query_text, ranked_ids):
  #Returns the rank (1 = top) of the first product labeled 'Exact' for this query, or None if no Exact product is in ranked_ids
  #Pass the full ranking (k=len(catalog)): with only the top 10, a query whose first Exact product is far down the list returns None
  query_id = queries.loc[queries['query'] == query_text, 'query_id'].iloc[0]
  exact = set(labels.loc[(labels['query_id'] == query_id) & (labels['label'] == 'Exact'), 'product_id'])
  for rank, pid in enumerate(ranked_ids, start=1):
    if pid in exact:
      return rank
  return None


#Part 2
#Print the top 10 product names and the first_exact_rank of each query. Why does each query land where it does?
for query in EXAMPLE_QUERIES:
  pass


#Part 3
#Add one rule that should improve the matching (for example: strip plural endings, join adjacent query words, count matches in the
#product name more than matches in the description, or weight each shared word by how rare it is (its IDF)). You may also invent your own rule
def search_overlap_improved(query, k=10):
  #insert your rule here
  pass
  #return [(product_id, score), ...]


#Part 4
#Test both searches on a larger set of queries from queries.csv (you may write a function that tests all of them)
#Compare first_exact_rank before and after. Does your rule help every query? Find one it makes worse


#Part 5
#Propose a better tie-breaker using the information in catalog and test it the same way
def search_overlap_tiebreak(query, k=10):
  #start from your search in Part 3 and change only how products with the same score are ordered
  pass
  #return [(product_id, score), ...] for the top k


#Part 6
#Write your metric(s) here, e.g. precision_at_k, recall_at_k, mrr or ndcg_at_k (not covered in class)
#Potentially helpful resource: https://www.geeksforgeeks.org/nlp/evaluation-metrics-for-retrieval-augmented-generation-rag-systems/
#Decide whether 'Partial' counts as relevant, and if you use nDCG how to score it
def evaluate(search_function, k=10):
  #insert code that runs search_function on every query in queries.csv and returns the average of your chosen metric(s)
  pass
  #return average_score


#Part 7
#Lexical search: choose which fields to search (name, description, category, other columns, or a combination) and justify your choice in the report
def search_lexical(query, k=10):
  #insert code for your lexical engine: keep your improved overlap search from Parts 3-5, or switch to TF-IDF with cosine similarity (lecture)
  #If you use TfidfVectorizer, keep its matrix sparse: do NOT call .toarray()
  pass
  #return [(product_id, score), ...] for the top k, highest score first


#Part 8
#Semantic search: again choose and justify the fields you embed.
def embed_text(text, E, vocabulary):
  #average the word vectors (columns of E) of the known words in text. Skip words that are not in vocabulary
  #If no word is known, return a zero vector of length E.shape[0]
  #Tip: common words like 'i', 'my' or 'for' carry little meaning; try skipping them when averaging
  pass
  #return vector

product_vectors = None

def search_embeddings(query, k=10):
  #embed the query and rank products by cosine similarity.
  #Hint: embed every product ONCE (product_vectors) before searching, there are a lot of these
  pass
  #return [(product_id, score), ...] for the top k, highest score first


#Part 9
def search_hybrid(query, k=10):
  #combines search_lexical and search_embeddings into one ranking. One option from lecture is reciprocal rank fusion: score(d) = sum over engines of 1 / (60 + rank(d))
  #The two engines' scores are on different scales; keep that in mind if you weight them
  #Resource: https://weaviate.io/blog/hybrid-search-explained
  pass
  #return [(product_id, score), ...] for the top k, highest score first


#Part 10
#Compare search_lexical, search_embeddings and search_hybrid using evaluate()
#Find example queries where the engines disagree and explain why


#AI customer
MAX_TURNS = 5
#Set your key as an environment variable in the same terminal you run Python from
#  Windows PowerShell:        $env:GENAI_API_KEY = "your-key-here"
#  macOS / Linux:             export GENAI_API_KEY="your-key-here"
API_KEY = os.environ.get('GENAI_API_KEY')

#change model if you would like
MODEL = 'llama3.1:latest'
GENAI_URL = 'https://genai.rcac.purdue.edu/api/chat/completions'

def llm(messages, model=MODEL):
  #Sends messages (a list of {"role": ..., "content": ...} dictionaries) to Purdue GenAI Studio and returns the reply text
  response = requests.post(GENAI_URL, headers={'Authorization': 'Bearer ' + API_KEY}, json={'model': model, 'messages': messages, 'stream': False}, timeout=120)
  if response.status_code not in (200, 429): raise RuntimeError('GenAI Studio error %d: %s' % (response.status_code, response.text))
  reply = response.json() if response.status_code == 200 else None
  if reply and 'choices' in reply: return reply['choices'][0]['message']['content']
  raise RuntimeError('No reply from GenAI Studio (rate limit?): wait a minute and try again')


#Part 11
def salesperson_reply(request, k=5):
  #serves as your store's search system. Start from your best engine from Part 10. You can add more like filters on catalog columns (price, size, style, ...),
  #searching coarse to fine, or using llm() to understand the request or to write a chatbot-style reply from the results
  #averaged word vectors struggle with long, chatty messages because the few words that matter get buried in the average
  #A sentence embedder such as all-MiniLM-L6-v2 embeds the whole message at once (optional: pip install sentence-transformers,
  #then embed every product once and save the vectors). Whichever you use, try embedding more than the product name, e.g. its style, color and material
  #More resources on advanced RAG techniques: https://weaviate.io/blog/advanced-rag
  pass
  #return text the customer will read, perhaps one line per product with its name and price


#Part 12
#system prompt examples: https://prompts.chat/book/10-system-prompts-personas
CUSTOMER_PROMPT = """
Write your AI customer's system prompt here. Describe who they are, what they need, their hard constraints (budget, size, etc), their preferences, and how they talk.
Tell them how to end the conversation, for example, "DONE: <product name>" when they choose or "GIVE UP" when nothing fits.
You could lightly base the customer on one product from the catalog to see if your salesperson finds it, or on a fictional character, say Shrek.
"""


#Part 13
def run_conversation(customer_prompt, max_turns=MAX_TURNS):
  #the conversation loop from lecture: the customer writes a request -> salesperson_reply -> show the results to the customer ->
  #the customer refines the request, chooses a product, or gives up (or max_turns is reached). Save the whole conversation for your report
  #To the customer LLM, its own messages are 'assistant' and the salesperson's are 'user'. Start its messages with the system
  #prompt and an opening 'user' message such as "Salesperson: Welcome! What are you looking for today?"
  pass
  #return conversation (a list of {"role": ..., "content": ...} messages)


conversation = run_conversation(CUSTOMER_PROMPT)
print(conversation[-1]['content'])
#Judge your conversation here: were the products shown the right kind and within the customer's budget, and did the customer choose something 
#that was actually shown? The labels don't cover chatty messages, so decide how to judge and explain it in the report
