import chromadb
from pathlib import Path

client = chromadb.PersistentClient(
    path=str(Path("medical_knowledge/vector_store"))
)

collection = client.get_collection("medical_knowledge")

titles = [
    "Diabetes Type 1",
    "Diabetes Complications",
    "Diabetic Heart Disease",
    "High Blood Pressure in Pregnancy",
    "Asthma in Children",
    "Mycobacterial Infections",
]

for title in titles:
    result = collection.get(
        where={"title": title},
        include=["documents"]
    )

    print("\n" + "=" * 80)
    print("TITLE:", title)
    print("CHUNKS:", len(result["documents"]))

    for i, document in enumerate(result["documents"]):
        print(f"\n--- CHUNK {i + 1} ---")
        print(document[:1200])
