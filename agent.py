import re
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate


# ---------------------------------------------------------
#  PII MASKING FUNCTION (name + email)
# ---------------------------------------------------------
def mask_pii(text: str) -> str:
    # Mask email
    text = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "[EMAIL_MASKED]", text)

    # Mask names like "Alice Johnson"
    text = re.sub(r"\b([A-Z][a-z]+)\s([A-Z][a-z]+)\b", "[NAME_MASKED]", text)

    return text


# ---------------------------------------------------------
#  DATABASE OF 5 USERS WITH REQUIRED FIELDS
# ---------------------------------------------------------
DATABASE = {
    1: {"name": "Alice Johnson", "age": 25, "cibil_score": 720, "email": "alice@example.com"},
    2: {"name": "Bob Smith", "age": 32, "cibil_score": 650, "email": "bob.smith@example.com"},
    3: {"name": "Charlie Brown", "age": 29, "cibil_score": 690, "email": "charlie.b@example.com"},
    4: {"name": "Dana White", "age": 41, "cibil_score": 750, "email": "dana.w@example.com"},
    5: {"name": "Ethan Clark", "age": 36, "cibil_score": 710, "email": "ethan.c@example.com"},
}


# ---------------------------------------------------------
#  SET UP OLLAMA MODEL (llama3.2)
# ---------------------------------------------------------
llm = Ollama(model="llama3.2")


prompt = PromptTemplate(
    input_variables=["masked_data"],
    template="""
You are an assistant analyzing NON-PII user data.

User Data (PII removed):
{masked_data}

Explain what the age and CIBIL score indicate about this user. 
DO NOT guess or infer any hidden personal information.
"""
)


# ---------------------------------------------------------
#  PROCESS USER — MASK PII, SEND ONLY NON-PII DATA
# ---------------------------------------------------------
def process_user(user_id: int):
    if user_id not in DATABASE:
        raise ValueError("Invalid user ID selected.")

    user = DATABASE[user_id]

    # Prepare raw data text block
    raw_text = f"""
Name: {user['name']}
Email: {user['email']}
Age: {user['age']}
CIBIL Score: {user['cibil_score']}
"""

    # Mask PII fields (name + email)
    masked_text = mask_pii(raw_text)

    # Send to LLM
    response = llm.invoke(prompt.format(masked_data=masked_text))

    return masked_text, response


# ---------------------------------------------------------
#  MAIN SCRIPT
# ---------------------------------------------------------
if __name__ == "__main__":
    print("Users available: 1, 2, 3, 4, 5")

    user_id = int(input("Enter the user ID to process: "))

    masked, llm_response = process_user(user_id)

    print("\n================ MASKED DATA SENT TO LLM ================\n")
    print(masked)

    print("\n====================== LLM RESPONSE ======================\n")
    print(llm_response)
