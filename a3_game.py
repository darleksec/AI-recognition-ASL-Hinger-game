"""
Hinger Project
Coursework 001 for: CMP-5058A Artificial Intelligence

Module: a3_game.py

@author: B15 (100487471, 100464192, 100476374, 100464083)
@date:   23/11/2026
"""

import time
from a1_state import State
from a2_agent import Agent


# -----------------------------------------------------------------------
# Task 3b: Extra features - move counter and time used by each player
# -----------------------------------------------------------------------

#This prints the number of moves made and the total time each player has used and is called at every possibility the game could end
def print_game_stats(names, moves_made, players_times):
    print(f"Moves made: {moves_made}")
    print(f"Time used: {names[0]} = {players_times[0]:.4f} s, {names[1]} = {players_times[1]:.4f} s")

#This simulates a full game of Hinger between two players if a player is None then it is a human who types their moves
def play(state, agentA, agentB):

    # -------------------------------------------------------------------
    # Task 3.1: Alternate turns between agentA and agentB
    # -------------------------------------------------------------------
    #The players are stored in a list so they can be accessed by an index
    agents = [agentA, agentB]
    names = []
    for i in range(2):
        #If the player is None then they are human, so they are called Human A or Human B
        if agents[i] is None:
            names.append('Human ' + 'AB'[i])
        else:
            names.append(agents[i].name)

    #Both players start with 100 points
    players_scores = [100, 100]

    #This counts how many legal moves have been made in the game
    moves_made = 0
    #Both players start with 0 seconds used
    players_times = [0.0, 0.0]

    #agentA moves first as it is stored at index 0
    turn = 0

    print("Starting board:")
    print(state)

    #The game loops until there are no counters left
    while not state.is_game_over():
        current_agent = agents[turn]
        #The other player is always the opposite index (0 -> 1, 1 -> 0)
        opponent_index = 1 - turn
        print(f"{names[turn]}'s turn")

        #Task 3b - it starts the timer before the player chooses their move
        start_time = time.perf_counter()
        if current_agent is None:
            #A human types a letter, the whitespace is removed and it is made uppercase
            move = input("Enter a move (A-Y, or Z to end the game): ").strip().upper()
        else:
            #The agent chooses its move from the current state of the board
            move = current_agent.next_move(state)
        #The timer stops and adds the time taken to the player's total
        end_time = time.perf_counter()
        players_times[turn] = players_times[turn] + (end_time - start_time)
        print(f"{names[turn]} plays {move}")

        # ---------------------------------------------------------------
        # Task 3.2: Detects when the game is over
        # ---------------------------------------------------------------
        #If a player chooses Z the game ends straight away and they lose
        if move == 'Z':
            print(f"{names[turn]} declared the end of the game with Z and loses.")
            print(f"{names[opponent_index]} wins with {players_scores[opponent_index]} points.")
            print_game_stats(names, moves_made, players_times)
            return names[opponent_index], players_scores[opponent_index]

        # ---------------------------------------------------------------
        # Task 3.3: Detects when a player makes an illegal move
        # ---------------------------------------------------------------
        #An illegal move ends the game and the opponent wins
        if not state.is_legal(move):
            print(f"{move} is an illegal move, so {names[turn]} loses.")
            print(f"{names[opponent_index]} wins with {players_scores[opponent_index]} points.")
            print_game_stats(names, moves_made, players_times)
            return names[opponent_index], players_scores[opponent_index]

        #Converts the letter into its row and column on the board
        row, col = state.letter_to_cell(move)
        #Works out the cost of the move and adds 100 if the cell is a hinger
        move_cost = state.cost(move)
        hinger_bonus = 0
        if state.is_hinger(row, col):
            hinger_bonus = 100
        #This updates the player's score with the cost and the hinger bonus
        players_scores[turn] = players_scores[turn] - move_cost + hinger_bonus

        state.move(move)
        #Task 3b - this adds one to the move counter as a legal move has been made
        moves_made = moves_made + 1

        #Prints the cost, bonus, scores, number of moves and the board after the move
        print(f"Cost: {move_cost}, hinger bonus: {hinger_bonus}")
        print(f"Scores: {names[0]} = {players_scores[0]}, {names[1]} = {players_scores[1]}")
        print(f"Moves made: {moves_made}")
        print(state)

        #Switches to the other player
        turn = opponent_index

    # -------------------------------------------------------------------
    # Task 3.2: Finalises the outcome of the game
    # -------------------------------------------------------------------

    #All the counters have been removed so the final scores are printed
    print("All counters have been removed.")
    print(f"Final scores: {names[0]} = {players_scores[0]}, {names[1]} = {players_scores[1]}")
    print_game_stats(names, moves_made, players_times)

    #If playerA has the higher score then they win
    if players_scores[0] > players_scores[1]:
        print(f"{names[0]} wins.")
        return names[0], players_scores[0]
    #If playerB has the higher score then they win
    if players_scores[1] > players_scores[0]:
        print(f"{names[1]} wins.")
        return names[1], players_scores[1]
    #If both players have the same score then the game is a draw
    print("The game is a draw.")
    return None


# -----------------------------------------------------------------------
# Task 3a: tester() - These are all the tests
# -----------------------------------------------------------------------
def tester():

    #A scripted player plays a fixed list of moves in order
    class ScriptedPlayer:
        def __init__(self, name, moves):
            self.name = name
            self.moves = moves

        #Returns the next move from the list and removes it
        def next_move(self, state):
            return self.moves.pop(0)

    #Makes a new copy of State s1 from Figure 1.1 for each test
    def make_s1():
        return State([[1, 1, 0, 0, 1],
                      [1, 1, 0, 0, 0],
                      [0, 0, 1, 1, 1],
                      [0, 0, 0, 1, 1],
                      [0, 0, 0, 0, 1]])

    #Test 1 - Real agent vs real agent
    #Checks that two agents can play a full game against each other
    print("=== Test 1: Agent A vs Agent B on s1 ===")
    result = play(make_s1(), Agent('Agent A'), Agent('Agent B'))
    print("Agent A vs Agent B result:", result)
    print()

    #Test 2 - Playing on an empty cell
    #The scripted player empty Cell plays C so it loses straight away, Agent B wins with 100 points because no move was made
    print("=== Test 2: Illegal move on an empty cell ===")
    result = play(make_s1(), ScriptedPlayer('Scripted Empty Cell', ['C']), Agent('Agent B'))
    print("Illegal move (expected winner Agent B):", result)
    print()

    #Test 3 - Playing a letter that isn't on the board
    #? isn't a valid letter so the scripted player other Characters loses and Agent B wins with 100 points
    print("=== Test 3: Invalid letter ===")
    result = play(make_s1(), ScriptedPlayer('Scripted Other Characters', ['?']), Agent('Agent B'))
    print("Invalid letter (expected winner Agent B):", result)
    print()

    #Test 4 - Playing Z to end the game
    #Agent A moves first and takes the hinger M the scripted layer Quitter then plays Z so it loses and Agent A wins with 197
    print("=== Test 4: Player declares Z ===")
    result = play(make_s1(), Agent('Agent A'), ScriptedPlayer('Scripted Quitter', ['Z']))
    print("Z declared (expected ('Agent A', 197)):", result)
    print()

    #Test 5 - Draw
    #Two single counters that each cost 0 and aren't hingers so both agents end on 100 points
    print("=== Test 5: Draw ===")
    draw_board = State([[1, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 1]])
    result = play(draw_board, Agent('Agent A'), Agent('Agent B'))
    print("Draw (expected None):", result)
    print()

    #Test 6 - Correct scoring, using the same moves as the a1_state tests
    #Alice plays Y and the cost is 2 and ther is no bonus) so Alice's score should be 98 Bob then plays Z so Alice wins and Alice's score is returned
    print("=== Test 6a: Scoring for Y ===")
    result = play(make_s1(), ScriptedPlayer('Scripted Alice', ['Y']),
                  ScriptedPlayer('Scripted Bob', ['Z']))
    print("Alice after Y (expected ('Scripted Alice', 98)):", result)
    print()

    #Alice plays Y, Bob plays M the cost is 3 and hinger +100 so Bob has 197 Alice then plays Z so Bob wins and Bob's score is returned
    print("=== Test 6b: Scoring for M ===")
    result = play(make_s1(), ScriptedPlayer('Scripted Alice', ['Y', 'Z']),
                  ScriptedPlayer('Scripted Bob', ['M']))
    print("Bob after M (expected ('Scripted Bob', 197)):", result)
    print()

    #Test 7 - An agent returns None
    #The scripted agent returns None instead of a letter which should be an illegal move so instead of crashing Agent B should win with 100 points
    print("=== Test 7: Agent returns None ===")
    result = play(make_s1(), ScriptedPlayer('Scripted Broken Agent', [None]), Agent('Agent B'))
    print("None move (expected winner Agent B):", result)


#This runs tester only when the file is run directly not when it is imported
if __name__ == '__main__':
    tester()
