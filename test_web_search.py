from web_search import search_web

query = "Who is the current Prime Minister of Pakistan?"

response = search_web(query)

if response["success"]:

    print("\nSEARCH SUCCESSFUL\n")

    for result in response["results"]:
        print("Title:", result["title"])
        print("URL:", result["url"])
        print("Information:", result["content"])
        print("-" * 60)

else:
    print("Search failed:", response["error"])