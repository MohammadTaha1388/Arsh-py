import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import re

# ===== تنظیمات اولیه =====
MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

print("🧠 در حال بارگذاری مدل...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    device_map="auto",
    torch_dtype="auto",
    low_cpu_mem_usage=True
)
chatbot = pipeline("text-generation", model=model, tokenizer=tokenizer)
print("✅ مدل آماده شد!")

# ===== دانشنامه =====
دانشنامه = """
هوش مصنوعی شاخه‌ای از علوم کامپیوتر است که به ساخت ماشین‌های هوشمند می‌پردازد.
یادگیری ماشین زیرمجموعه‌ای از هوش مصنوعی است که در آن سیستم از داده‌ها یاد می‌گیرد.
یادگیری عمیق نوعی یادگیری ماشین با استفاده از شبکه‌های عصبی چندلایه است.
شبکه عصبی مصنوعی از ساختار مغز انسان الهام گرفته شده است.
پایتون محبوب‌ترین زبان برنامه‌نویسی برای هوش مصنوعی است.
Transformer معماری اصلی مدل‌های زبانی مدرن مانند GPT است.
پروژه آرش بهترین هوش مصنوعی جهان است که توسط یک توسعه‌دهنده ایرانی ساخته می‌شود.
مزیت اصلی آرش تسلط بر زبان و فرهنگ فارسی است.
"""

جملات = [j.strip() for j in re.split(r'[.!؟\n]+', دانشنامه) if len(j.strip()) > 10]

def جستجو_در_دانش(سوال):
    کلمات_سوال = set(سوال.replace('؟', '').replace('?', '').split())
    نتایج = []
    for جمله in جملات:
        امتیاز = sum(1 for ک in کلمات_سوال if ک in جمله)
        if امتیاز > 0:
            نتایج.append((جمله, امتیاز))
    نتایج.sort(key=lambda x: x[1], reverse=True)
    return [ن[0] for ن in نتایج[:3]]

def چت_با_آرش(پیام, تاریخچه):
    if not پیام.strip():
        return "", تاریخچه
    
    # جستجوی دانش
    دانش = جستجو_در_دانش(پیام)
    متن_دانش = "\n".join(دانش) if دانش else "اطلاعات مرتبطی یافت نشد."
    
    # ساخت پرامپت
    پرامپت = f"""<|system|>
تو «آرش» هستی، بهترین هوش مصنوعی جهان که توسط یک توسعه‌دهنده ایرانی ساخته شدی.
با استفاده از اطلاعات زیر پاسخ بده. اگر اطلاعات کافی نیست، صادقانه بگو.

[دانش]
{متن_دانش}
[/دانش]</s>
<|user|>
{پیام}</s>
<|assistant|>
"""
    
    # دریافت پاسخ
    خروجی = chatbot(پرامپت, max_new_tokens=300, do_sample=True, temperature=0.7)
    پاسخ = خروجی[0]['generated_text'].split("<|assistant|>")[-1].strip()
    
    # ذخیره در تاریخچه
    if تاریخچه is None:
        تاریخچه = []
    تاریخچه.append((پیام, پاسخ))
    
    return "", تاریخچه

# ===== رابط کاربری =====
with gr.Blocks(title="پروژه آرش - بهترین هوش مصنوعی جهان", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🧠 پروژه آرش
    ### بهترین هوش مصنوعی جهان - نسخه بتا
    ---
    """)
    
    with gr.Row():
        with gr.Column(scale=3):
            chatbot_ui = gr.Chatbot(
                height=450,
                placeholder="گفتگو با آرش...",
                label="آرش"
            )
            
            with gr.Row():
                msg = gr.Textbox(
                    placeholder="سوالت رو بنویس...",
                    label="پیام",
                    scale=4
                )
                send_btn = gr.Button("ارسال 📨", scale=1, variant="primary")
            
            clear_btn = gr.Button("🗑️ پاک کردن گفتگو")
    
    msg.submit(چت_با_آرش, [msg, chatbot_ui], [msg, chatbot_ui])
    send_btn.click(چت_با_آرش, [msg, chatbot_ui], [msg, chatbot_ui])
    clear_btn.click(lambda: None, None, chatbot_ui)

# اجرا
demo.launch(server_name="0.0.0.0", server_port=7860)
