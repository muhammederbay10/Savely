"""Signup and account linking: the gate in front of ingestion and the pairing of accounts.

Decision record 0023. A sender without a Savely account is sent the signup link
and nothing they send is stored. On the website they verify an email and get a
pairing code; they send it to the bot from their own chat, confirm the masked
email in Instagram and the detected handle on the website, and the two are linked.
"""
