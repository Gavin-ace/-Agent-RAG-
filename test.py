import os

from dotenv import load_dotenv
load_dotenv()

import os
print("Key loaded:", os.getenv("MOONSHOT_API_KEY")[:10] + "****")  # 只打印前几位确认