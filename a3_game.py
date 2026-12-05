"""
Hinger Project
Coursework 001 for: CMP-5058A Artificial Intelligence

Module: a3_game.py

@author: B15 (100487471, 100464192, 100476374, 100464083)
@date:   23/11/2026
"""

from a1_state import State
from a2_agent import Agent

#This simulates a full game of Hinger between two players
#If a player is None then it is a human who types their moves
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

        if current_agent is None:
            #A human types a letter, the whitespace is removed and it is made uppercase
            move = input("Enter a move (A-Y, or Z to end the game): ").strip().upper()
        else:
            #The agent chooses its move from the current state of the board
            move = current_agent.next_move(state)
        print(f"{names[turn]} plays {move}")

        # ---------------------------------------------------------------
        # Task 3.2: Detects when the game is over
        # ---------------------------------------------------------------
        #If a player chooses Z the game ends straight away and they lose
        if move == 'Z':
            print(f"{names[turn]} declared the end of the game with Z and loses.")
            print(f"{names[opponent_index]} wins with {players_scores[opponent_index]} points.")
            return names[opponent_index], players_scores[opponent_index]

        # ---------------------------------------------------------------
        # Task 3.3: Detects when a player makes an illegal move
        # ---------------------------------------------------------------
        #An illegal move (empty cell, letter not on the board or None) ends the game and the opponent wins
        if not state.is_legal(move):
            print(f"{move} is an illegal move, so {names[turn]} loses.")
            print(f"{names[opponent_index]} wins with {players_scores[opponent_index]} points.")
            return names[opponent_index], players_scores[opponent_index]

        #Converts the letter into its row and column on the board
        row, col = state.letter_to_cell(move)
        #Works out the cost of the move and adds 100 if the cell is a hinger
        move_cost = state.cost(move)
        hinger_bonus = 0
        if state.is_hinger(row, col):
            hinger_bonus = 100
        #Updates the player's score with the cost and the hinger bonus
        players_scores[turn] = players_scores[turn] - move_cost + hinger_bonus

        state.move(move)

        #Prints the cost, bonus, scores and the board after the move
        print(f"Cost: {move_cost}, hinger bonus: {hinger_bonus}")
        print(f"Scores: {names[0]} = {players_scores[0]}, {names[1]} = {players_scores[1]}")
        print(state)

        #Switches to the other player
        turn = opponent_index

    # -------------------------------------------------------------------
    # Task 3.2: Finalises the outcome of the game
    # -------------------------------------------------------------------

    #All the counters have been removed so the final scores are printed
    print("All counters have been removed.")
    print(f"Final scores: {names[0]} = {players_scores[0]}, {names[1]} = {players_scores[1]}")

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

    #Three kinds of player are used in these tests:
    #   Real agent         - our Agent from a2_agent.py, it chooses its own moves with alpha-beta
    #                        (called Agent A and Agent B)
    #   Scripted player    - stands in for a human and plays a fixed list of moves, so a test can
    #                        force a move a real agent would never make (Alice and Bob as in the
    #                        a1_state.py tests, Empty Cell, Other Characters and the Quitter)
    #   Scripted agent     - stands in for a faulty agent that returns something that isn't a move
    #The first player given to play() always moves first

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
    #Checks that two agents can play a full game against each other (the winner isn't fixed)
    print("=== Test 1: Agent A vs Agent B on s1 ===")
    result = play(make_s1(), Agent('Agent A'), Agent('Agent B'))
    print("Agent A vs Agent B result:", result)
    print()

    #Test 2 - Playing on an empty cell
    #Empty Cell (scripted player) plays C, which is empty, so it loses straight away
    #Agent B wins with 100 points because no move was made
    print("=== Test 2: Illegal move on an empty cell ===")
    result = play(make_s1(), ScriptedPlayer('Scripted Empty Cell', ['C']), Agent('Agent B'))
    print("Illegal move (expected winner Agent B):", result)
    print()

    #Test 3 - Playing a letter that isn't on the board
    #? isn't a valid letter so Other Characters (scripted player) loses and Agent B wins with 100 points
    print("=== Test 3: Invalid letter ===")
    result = play(make_s1(), ScriptedPlayer('Scripted Other Characters', ['?']), Agent('Agent B'))
    print("Invalid letter (expected winner Agent B):", result)
    print()

    #Test 4 - Playing Z to end the game
    #Agent A moves first and takes the hinger M (100 + 100 - 3 = 197)
    #The Quitter (scripted player) then plays Z, so it loses and Agent A wins with 197
    print("=== Test 4: Player declares Z ===")
    result = play(make_s1(), Agent('Agent A'), ScriptedPlayer('Scripted Quitter', ['Z']))
    print("Z declared (expected ('Agent A', 197)):", result)
    print()

    #Test 5 - Draw
    #Two single counters that each cost 0 and aren't hingers, so both agents end on 100 points
    print("=== Test 5: Draw ===")
    draw_board = State([[1, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 1]])
    result = play(draw_board, Agent('Agent A'), Agent('Agent B'))
    print("Draw (expected None):", result)
    print()

    #Test 6 - Correct scoring, using the same moves as the a1_state.py tests
    #Both players are scripted so the exact moves are known
    #Alice plays Y (cost 2, no bonus) so her score should be 100 - 2 = 98
    #Bob then plays Z so Alice wins and her score is returned
    print("=== Test 6a: Scoring for Y ===")
    result = play(make_s1(), ScriptedPlayer('Scripted Alice', ['Y']),
                  ScriptedPlayer('Scripted Bob', ['Z']))
    print("Alice after Y (expected ('Scripted Alice', 98)):", result)
    print()

    #Alice plays Y, Bob plays M (cost 3, hinger +100) so Bob has 100 + 100 - 3 = 197
    #Alice then plays Z so Bob wins and his score is returned
    print("=== Test 6b: Scoring for M ===")
    result = play(make_s1(), ScriptedPlayer('Scripted Alice', ['Y', 'Z']),
                  ScriptedPlayer('Scripted Bob', ['M']))
    print("Bob after M (expected ('Scripted Bob', 197)):", result)
    print()

    #Test 7 - An agent returns None
    #The scripted agent returns None instead of a letter, like an agent with a bug
    #It should be treated as an illegal move instead of crashing, so Agent B wins with 100 points
    print("=== Test 7: Agent returns None ===")
    result = play(make_s1(), ScriptedPlayer('Scripted Broken Agent', [None]), Agent('Agent B'))
    print("None move (expected winner Agent B):", result)


#This runs tester only when the file is run directly not when it is imported
if __name__ == '__main__':
    tester()
