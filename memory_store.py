from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

class LongTermMemory:
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        # 🔧 Expanded knowledge base
        docs = [
            Document(page_content="To reset your password, go to the login page and click 'Forgot Password'. Enter your email and follow the instructions sent to you."),
            Document(page_content="If your internet is not working, restart the router by unplugging it for 30 seconds. Also check all cable connections."),
            Document(page_content="If your computer is running slow, open Task Manager, close unused applications, and consider restarting the system."),
            Document(page_content="Refunds are processed within 5 to 7 business days after approval. Contact billing for status updates."),
            Document(page_content="For further technical support, email support@company.com or call 1-800-SUPPORT during business hours."),
            Document(page_content="To install software, download the installer from the official website and run it with administrator privileges."),
            Document(page_content="If you forgot your username, check your original registration email or contact the helpdesk."),
            Document(page_content="VPN setup requires downloading the company VPN client, entering your credentials, and selecting the nearest server."),
            Document(page_content="Blue screen errors (BSOD) are often caused by driver issues. Update your drivers or run Windows Memory Diagnostic."),
            Document(page_content="If your printer is not printing, check if it's online, clear the print queue, and restart the print spooler service."),
        ]

        self.vectorstore = FAISS.from_documents(docs, self.embeddings)

    def search(self, query: str, k: int = 3) -> list:
        results = self.vectorstore.similarity_search(query, k=k)
        return [doc.page_content for doc in results]