from haystack.dataclasses import ChatMessage
from haystack.components.generators.chat import HuggingFaceLocalChatGenerator

# Khởi tạo Generator (Ví dụ dùng mô hình nhỏ gọn như Zephyr)
# Chú ý quá trình tải mô hình sẽ mất chút thời gian tùy thuộc vào tốc độ mạng của bạn
generator = HuggingFaceLocalChatGenerator(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    task="text-generation",
    generation_kwargs={
        "max_new_tokens": 100,
        "temperature": 0.7,
    }
)

# Chạy warm-up (nạp model lên RAM)
print("Đang tải model (lần đầu sẽ rất lâu)...")
generator.warm_up()
print("... Tải model thành công!")

# Tạo đầu vào tin nhắn Chat
messages = [ChatMessage.from_user("Bạn hãy cho tôi một lời khuyên về cuộc sống ngắn gọn. Tôi đang rất nản chí sau khi học khóa học mà hay bỏ dở giữa chừng")]

# Chạy Model API
print("Đang đợi AI sinh kết quả...")
response = generator.run(messages)

# Xem kết quả
print(response["replies"][0].text)
