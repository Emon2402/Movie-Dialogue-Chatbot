import json
import os

def create_pairs():
    lines_file = 'movie_lines.txt'
    output_file = 'movie_quotes.json'
    
    if not os.path.exists(lines_file):
        print(f"Fehler: {lines_file} nicht gefunden!")
        return

    print("Verarbeite movie_lines.txt...")
    pairs = []
    
    with open(lines_file, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            parts = line.strip('\n').split('\t')
            if len(parts) == 2:
                pairs.append({
                    "human": parts[0].strip(),
                    "assistant": parts[1].strip()
                })

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(pairs, f, indent=2, ensure_ascii=False)
    
    print(f"Fertig! {len(pairs)} Paare wurden in {output_file} gespeichert.")

if __name__ == "__main__":
    create_pairs()