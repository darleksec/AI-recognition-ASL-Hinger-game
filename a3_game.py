"""
Hinger Project
Coursework 001 for: CMP-5058A Artificial Intelligence

Module: a3_game.py

@author: B15 (100487471, 100464192, 100476374, 100464083)
@date:   23/11/2026
"""

from a1_state import State
from a2_agent import Agent

#simulates the ffull game of Hinger between two players
def play(state, agentA, agentB):

    # -------------------------------------------------------------------
    # Task 3.1: Alternate turns between agentA and agentB
    # -------------------------------------------------------------------
    #Players are stored in a list so that thy can be accessed by an index
    agents = [agentA, agentB]
    names = []
    for i in range(2):
        # If the agent is none, then the player is human and so it will call them human A or human B 
        if agents[i] is None:
            names.append('Human ' + 'AB'[i])
        else:
            names.append(agents[i].name)

    # Both players start with 100 points
    players_scores = [100, 100]

    # agentA moves first as it is stored at index 0
    turn = 0

    print("Starting board:")
    print(state)

    # The game play loops until there are no more counters  
    while not state.is_game_over():
        current_agent = agents[turn]
        # The other player is always the opposite index (0 -> 1, 1 -> 0)
        opponent_index = 1 - turn
        # calculates the opponents index is the current player = 0 then the opponent =1
        other = 1 - turn
        print(f"{names[turn]}'s turn")

        if current_agent is None:
            #When a person enters a letter it takes away the whitespace and makes it uppercase
            move = input("Enter a move (A-Y, or Z to end the game): ").strip().upper()
        else:
            #lets the current agent choose its next move depending on the current state of the board
            move = current_agent.next_move(state)
        print(f"{names[turn]} plays {move}")

        # ---------------------------------------------------------------
        # Task 3.2: Detects when the game is over 
        # ---------------------------------------------------------------
        #if a player chooses Z then the game automatically ends and they loose the game
        if move == 'Z':
            print(f"{names[turn]} declared the end of the game with Z and loses.")
            print(f"{names[opponent_index]} wins with {players_scores[opponent_index]} points.")
            return names[opponent_index], players_scores[opponent_index]

        # ---------------------------------------------------------------
        # Task 3.3: Detects when a player makes an illegal move
        # ---------------------------------------------------------------
        if not state.is_legal(move):
            #this checks for an invalid move and if it's invalid then the game terminaes and the opponent wins
            print(f"{move} is an illegal move, so {names[turn]} loses.")
            print(f"{names[opponent_index]} wins with {players_scores[opponent_index]} points.")
            return names[opponent_index], players_scores[opponent_index]

        #Converts the letter into row or column for the board 
        row, col = state.letter_to_cell(move)
        move_cost = state.cost(move)
        hinger_bonus = 0
        #this calculates how much the move is worth and if its a hinger then it adds 100 to the score 
        cost = state.cost(move)
        bonus = 0
        if state.is_hinger(row, col):
            hinger_bonus = 100
        players_scores[turn] = players_scores[turn] - move_cost + hinger_bonus
            bonus = 100
            #this updates the players score based on the how much the move costs and if it was a hinger 
        scores[turn] = scores[turn] - cost + bonus

        state.move(move)

        print(f"Cost: {move_cost}, hinger bonus: {hinger_bonus}")
        print(f"Scores: {names[0]} = {players_scores[0]}, {names[1]} = {players_scores[1]}")
        #this prints the cost, bonus and updated scores and the state of the board after the move
        print(f"Cost: {cost}, hinger bonus: {bonus}")
        print(f"Scores: {names[0]} = {scores[0]}, {names[1]} = {scores[1]}")
        print(state)

        # Switch to the other player
        turn = opponent_index
        turn = other

    # -------------------------------------------------------------------
    # Task 3.2: This finalises the out come of the game 
    # -------------------------------------------------------------------

   
   #After all of the ocunters have been removed it prints the final scores
    print("All counters have been removed.")
    print(f"Final scores: {names[0]} = {players_scores[0]}, {names[1]} = {players_scores[1]}")
    if players_scores[0] > players_scores[1]:
    print(f"Final scores: {names[0]} = {scores[0]}, {names[1]} = {scores[1]}")

    #If playerA has the higher score then they win 
    if scores[0] > scores[1]:
        print(f"{names[0]} wins.")
        return names[0], players_scores[0]
    if players_scores[1] > players_scores[0]:
        return names[0], scores[0]
        #If playerB has the higher score then they win
    if scores[1] > scores[0]:
        print(f"{names[1]} wins.")
        return names[1], players_scores[1]
        return names[1], scores[1]
        #If both players have the same score then the game is a draw
    print("The game is a draw.")
    return None


# -----------------------------------------------------------------------
# Task 3a: tester() - These are all the tests
# -----------------------------------------------------------------------
def tester():

    # This is a fake player that plays a fixed list of moves in order so that we can test illegal moves, Z, and scoring
    class ScriptedPlayer:
        def __init__(self, name, moves):
            self.name = name
            self.moves = moves

        def next_move(self, state):
            # Gives back the next move from the list and removes it
            return self.moves.pop(0)

    # This makes a fresh copy of State s1 from Figure 1.1 for each test
    def make_s1():
        return State([[1, 1, 0, 0, 1],
                      [1, 1, 0, 0, 0],
                      [0, 0, 1, 1, 1],
                      [0, 0, 0, 1, 1],
                      [0, 0, 0, 0, 1]])

    # Test 1 - Agent vs Agent
    #This tests if the two agents can automatically play against eachother 
    print("=== Test 1: Agent vs Agent on s1 ===")
    result = play(make_s1(), Agent(), Agent('Bob'))
    print("Agent vs Agent result:", result)
    print()

    # Test 2 playing on an empty cell 
    #cell C is an empty cell so the player should loose and Bob should win 
    print("=== Test 2: Illegal move on an empty cell ===")
    result = play(make_s1(), TestPlayer('Cheater', ['C']), Agent('Bob'))
    print("Illegal move (expected winner Bob):", result)
    print()

    # Test 3 - Playing a letter that isn't on the board
    #? isnt a valid letter so the player should loose and Bob should win 
    print("=== Test 3: Invalid letter ===")
    result = play(make_s1(), TestPlayer('Cheater', ['?']), Agent('Bob'))
    print("Invalid letter (expected winner Bob):", result)
    print()

    # Test 4 - Playing Z to end the game
    #B15 should win because the agent should play Z
    print("=== Test 4: Player declares Z ===")
    result = play(make_s1(), Agent(), TestPlayer('Quitter', ['Z']))
    print("Z declared (expected winner B15):", result)
    print()

    # Test 5 - Draw 
    #There are two isolated single counters, each costs 0 and neither is a hinger so bothe players should get 100 points 
    print("=== Test 5: Draw ===")
    draw_board = State([[1, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 1]])
    result = play(draw_board, Agent(), Agent('Bob'))
    print("Draw (expected None):", result)
    print()

    # Test 6 - Correct a non-hinger move and a hinger move
    # Alice plays Y (cost 2, no bonus) so her score should be 100 - 2 = 98
    # Bob then plays Z so Alice wins and her score is returned
    print("=== Test 6a: Scoring for Y ===")
    result = play(make_s1(), TestPlayer('Alice', ['Y']),
                  TestPlayer('Bob', ['Z']))
    print("Alice after Y (expected ('Alice', 98)):", result)
    print()

    # Alice plays Y, Bob plays M (cost 3, hinger +100) so Bob has 100 + 100 - 3 = 197
    # Alice then plays Z so Bob wins and his score is returned
    print("=== Test 6b: Scoring for M ===")
    result = play(make_s1(), TestPlayer('Alice', ['Y', 'Z']),
                  TestPlayer('Bob', ['M']))
    print("Bob after M (expected ('Bob', 197)):", result)
    print()

    # Test 7 - Agent returns None
    #when the agent returns none it should be treated as an illegal move instead of crashing the game 
    print("=== Test 7: Agent returns None ===")
    result = play(make_s1(), TestPlayer('Broken', [None]), Agent('Bob'))
    print("None move (expected winner Bob):", result)

if __name__ == '__main__':
    tester()
