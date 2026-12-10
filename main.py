from agent import handle_message

print("Support agent ready. Type 'quit' to exit.")
while True:
    text = input("\nCustomer: ").strip()
    if text.lower() in {"quit", "exit"}:
        break
    result = handle_message(text, customer="cli-user")
    print(f"[intent={result['intent'].category} escalated={result['escalated']}]")
    print("Agent:", result["reply"])
