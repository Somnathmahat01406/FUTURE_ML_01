"""
LiveServer.py — TicketIQ Live Reload Companion Server
Run: python LiveServer.py
Visit: http://localhost:5500/Ticketiq.html
"""
import os
from livereload import Server

# Initialize Server
server = Server()

# Define files/directories to watch for instant browser reloading
print("🚀 LiveServer watching:")
print("  - Ticketiq.html")
print("  - reports/ directory")

server.watch('Ticketiq.html')
server.watch('reports/*')

# Start the live reload server on port 5500
print("\n" + "="*50)
print("  TicketIQ Live Server running at:")
print("  👉 http://localhost:5500/Ticketiq.html")
print("="*50 + "\n")

server.serve(port=5500, host='127.0.0.1')
