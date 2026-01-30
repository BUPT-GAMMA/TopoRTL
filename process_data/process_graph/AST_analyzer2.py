# coding=utf-8
import copy, sys, time, json
from DG import *


class AST_analyzer(object):
    def __init__(self, ast):
        self.__ast = ast
        self.graph = Graph()
        self.oper_label = 0
        self.const_label = 0
        self.wire_set = set()

        self.wire_dict = {}
        self.temp_dict = {}

        self.func_set = set()
        self.func_dict = {}

        self.partselect_exist = set()

    def AST2Graph(self, ast):
        self.traverse_AST(ast)
        self.graph.cal_node_width()
        self.eliminate_wires(self.graph)
        self.add_parent_edge()

    def traverse_AST(self, ast):
        node_type = ast.get_type()
        if node_type == 'Function':
            self.func_set.add(ast)
            self.analyze_function()
            return
        self.add_decl_node(ast, node_type)
        self.add_assign_edge(ast, node_type)

        for c in ast.children():
            self.traverse_AST(c)

    def add_parent_edge(self):
        for name, node in self.graph.node_dict.items():
            if node.father:
                if node.father in self.graph.node_dict.keys():
                    if self.graph.node_dict[node.father].type == 'Reg':
                        self.graph.add_edge(node.father, name)

    def func2graph(self, ast, input_list):
        nodetype = ast.get_type()
        if nodetype in ['Input']:
            input_list.append(str(ast.name))
        for c in ast.children():
            self.func2graph(c, input_list)

    def analyze_function(self):
        for f in self.func_set.copy():
            input_list = []
            assign_list = []
            self.func2graph(f, input_list)
            func_list = [input_list, f]
            self.func_dict[str(f.name)] = func_list
            self.func_set.remove(f)

    def add_decl_node(self, ast, node_type):
        if node_type == 'Decl':
            ll = len(ast.children())
            child = ast.children()[0]
            child_type = child.get_type()
            name = child.name
            width = self.get_width(child)
            self.graph.add_decl_node(name, child_type, width, None)
            if child_type == 'Wire':
                self.wire_set.add(name)

            if ll == 2:
                child2 = ast.children()[1]
                self.add_assign_edge(child2)

    def cal_width(self, ast):
        # First, check if msb and lsb attributes exist and are both simple integer constants.
        if (hasattr(ast, 'msb') and hasattr(ast, 'lsb') and
                ast.msb.get_type() == 'IntConst' and ast.lsb.get_type() == 'IntConst'):

            # If they are, we can safely calculate the static width.
            msb = int(ast.msb.value)
            lsb = int(ast.lsb.value)
            LHS = max(msb, lsb)
            RHS = min(msb, lsb)
            width = LHS - RHS + 1
            return width
        else:
            # If either msb or lsb is an expression (SystemCall, Identifier, etc.),
            # we cannot determine a static width. Return None to indicate it's dynamic.
            return None

    def get_width(self, ast):  # -> int
        width = ast.width
        dimens = ast.dimensions
        if width:
            width = self.cal_width(width)
        else:
            width = 1
        if dimens:
            length = dimens.lengths[0]
            length = self.cal_width(length)
        else:
            length = 1
        return width * length

    def add_assign_edge(self, ast, node_type=None, sub_dict=None):
        node_type = ast.get_type()
        ### directly assign
        if node_type in ['Assign', 'NonblockingSubstitution', 'BlockingSubstitution']:
            self.add_assign(ast, sub_dict=sub_dict)
        elif node_type == 'Block':
            ast_tuple = ast.statements
            for ast in ast_tuple:
                self.add_assign_edge(ast, sub_dict=sub_dict)
        ### nested if statement
        elif node_type == 'IfStatement':
            cond = ast.cond

            # --- START: new fix logic ---
            if sub_dict and cond.get_type() == 'Identifier' and cond.name in sub_dict:
                cond = sub_dict[cond.name]
            # --- END: new fix logic ---

            ts = ast.true_statement
            fs = ast.false_statement
            mux_name = 'Mux' + str(self.oper_label)
            self.oper_label += 1
            cond_width = self.get_node_width(cond)
            if not cond_width:
                if cond.get_type() == 'Concat':
                    cond_width = 2
            self.graph.add_decl_node(mux_name, 'Operator', cond_width, None)
            # add mux
            # 1. if without else -> no mux
            if not fs:
                self.add_assign(ts, sub_dict=sub_dict)
            elif fs.get_type() != 'NonblockingSubstitution':
                self.assign(cond, mux_name)
                LHS1 = self.add_assign(ts, mux_name, sub_dict=sub_dict)
                self.graph.add_edge(LHS1, mux_name)

            # 2. if with else -> one mux
            elif (ts != fs) and (ts.get_type() == fs.get_type()):
                self.assign(cond, mux_name)
                LHS0 = self.add_assign(fs, mux_name, sub_dict=sub_dict)
                LHS1 = self.add_assign(ts, mux_name, sub_dict=sub_dict)
                assert LHS0 == LHS1
                self.graph.add_edge(LHS1, mux_name)

            # 3. if else if -> multiple mux
            else:
                self.add_assign_edge(fs, sub_dict=sub_dict)

        ### nested case statement (REFACTORED LOGIC FOR AST)
        elif node_type in ['CaseStatement', 'CasezStatement', 'CasexStatement', 'UniqueCaseStatement']:
            first_case_statement = ast.caselist[0].statement
            target_Lval_ast = first_case_statement.left.var
            target_name = self.add_new_node(target_Lval_ast, sub_dict=sub_dict)
            mux_name = 'Mux' + str(self.oper_label)
            self.oper_label += 1
            mux_width = self.graph.node_dict[target_name].width
            self.graph.add_decl_node(mux_name, 'Operator', mux_width, None)
            self.graph.add_edge(target_name, mux_name)

            cond = ast.comp
            if sub_dict and cond.get_type() == 'Identifier' and cond.name in sub_dict:
                cond = sub_dict[cond.name]
            self.assign(cond, mux_name, sub_dict=sub_dict)

            for case_item in ast.caselist:
                rhs_ast = case_item.statement.right.var
                self.assign(rhs_ast, mux_name, sub_dict=sub_dict)

    def get_node_width(self, ast):
        node_type = ast.get_type()
        parent_type = ast.get_parent_type()

        if node_type == 'Identifier':
            # print(self.func_dict)
            width = self.graph.node_dict[ast.name].width

        elif node_type == 'Pointer':
            width = 1
        elif node_type == 'Partselect':
            self.add_new_node(ast)
            width = self.graph.node_dict[ast.var.name].width
        elif node_type == 'IntConst':
            width = self.get_width_num(ast.value)
        elif node_type in ['Concat']:
            width = None
        elif parent_type == 'UnaryOperator':
            width = self.get_node_width(ast.right)
        else:
            print(node_type)
            assert False

        return width

    def add_assign(self, ast, L=None, sub_dict=None):
        node_type = ast.get_type()
        if node_type == 'IfStatement':
            self.add_assign_edge(ast)
            return
        elif node_type == 'Block':
            ast_tuple = ast.statements
            for ast in ast_tuple:
                self.add_assign_edge(ast)
            return
        elif node_type in ['CaseStatement', 'CasezStatement', 'CasexStatement', 'UniqueCaseStatement']:
            self.add_assign_edge(ast)
            return
        elif node_type == 'EventStatement':
            return
        assert node_type in ['Assign', 'NonblockingSubstitution', 'BlockingSubstitution']
        Lval = ast.left
        Rval = ast.right
        assert (Lval.get_type() == 'Lvalue') and (Rval.get_type() == 'Rvalue')
        if Lval.var.get_type() == 'LConcat':
            for LH in self.add_new_node(Lval.var, sub_dict=sub_dict):  # Pass sub_dict
                self.assign(Rval.var, LH, sub_dict=sub_dict)  # Pass sub_dict
        else:
            LHS = self.add_new_node(Lval.var, sub_dict=sub_dict)  # Pass sub_dict
            if not L:
                self.assign(Rval.var, LHS, sub_dict=sub_dict)  # Pass sub_dict
            else:
                self.assign(Rval.var, L, sub_dict=sub_dict)  # Pass sub_dict
            return LHS

    def add_new_node(self, ast, sub_dict=None):
        node_type = ast.get_type()
        parent_type = ast.get_parent_type()
        if node_type == 'Identifier':
            node_name = ast.name
            # Apply substitution if applicable
            if sub_dict and node_name in sub_dict:
                replacement = sub_dict[node_name]
                # On the LHS, we expect the replacement to resolve to a variable name (string)
                if isinstance(replacement, str):
                    node_name = replacement
            # assert node_name in self.graph.node_dict.keys()
        elif node_type == 'Pointer':
            name = ast.var.name
            ptr = ast.ptr.value
            node_name = name + '.PTR' + ptr
            if node_name not in self.graph.node_dict.keys():
                self.graph.add_decl_node(node_name, 'Pointer', 1, name)
        elif node_type == 'Partselect':
            name = ast.var.name
            if (ast.msb.get_type() != 'IntConst' or ast.msb.get_type() != 'IntConst'):
                node_name = name
            else:
                msb = ast.msb.value
                lsb = ast.lsb.value
                width = self.cal_width(ast)
                node_name = name + '.PS' + msb + '_' + lsb
                if node_name not in self.graph.node_dict.keys():
                    self.graph.add_decl_node(node_name, 'Partselect', width, name)
        elif node_type == 'LConcat':
            node_list = ast.list
            node_name = []
            for node in node_list:
                name = self.add_new_node(node, sub_dict=sub_dict)  # Pass sub_dict
                node_name.append(name)
        else:
            print(node_type)
            assert False
        return node_name

    def unroll_syscall(self, ast):
        nodetype = ast.get_type()
        if (nodetype in ["SystemCall"]):
            ast = ast.args[0]
        return ast

    def assign(self, ast, parent_name, sub_dict=None):
        if ast.get_type() == 'Identifier' and sub_dict and ast.name in sub_dict:
            replacement = sub_dict[ast.name]
            if isinstance(replacement, str):
                # The replacement is a simple name (e.g., for the return value)
                # This becomes a direct edge in the graph.
                self.graph.add_edge(replacement, parent_name)
                return
            else:
                # The replacement is another AST node (an argument expression).
                # Recursively process this new node instead of the original identifier.
                self.assign(replacement, parent_name, sub_dict=sub_dict)
                return

        self.rt_flag = 0
        node_type = ast.get_type()
        parent_type = ast.get_parent_type()
        # ast.show()
        if parent_type == 'Constant':
            node_name = 'Constant' + str(self.const_label)
            self.const_label += 1
            width = self.get_width_num(ast.value)
            self.graph.add_decl_node(node_name, parent_type, width)
        elif parent_type in ['Operator', 'UnaryOperator']:
            node_name = str(node_type) + str(self.oper_label)
            self.oper_label += 1
            self.graph.add_decl_node(node_name, parent_type)
        elif parent_type in ['Concat', 'Repeat']:
            node_name = str(parent_type) + str(self.oper_label)
            self.oper_label += 1
            self.graph.add_decl_node(node_name, parent_type, 0)
        elif parent_type == 'Partselect':
            # zmy: 2025.9.1
            if ast.msb.get_type() == 'IntConst' and ast.lsb.get_type() == 'IntConst':
                part_check_exist = f"{ast.var.name}_{ast.msb.value}_{ast.lsb.value}"
                if part_check_exist in self.partselect_exist:
                    return
                self.partselect_exist.add(part_check_exist)

            var_ast = ast.var
            if sub_dict and var_ast.get_type() == 'Identifier' and var_ast.name in sub_dict:
                var_ast = sub_dict[var_ast.name]

            if var_ast.get_type() == 'Concat' and ast.msb.get_type() == 'IntConst' and ast.lsb.get_type() == 'IntConst':

                concat_parts = var_ast.list
                ps_msb = int(ast.msb.value)
                ps_lsb = int(ast.lsb.value)

                current_msb = 0
                simplified_ast = None

                for part in reversed(concat_parts):
                    part_width = self._get_ast_width(part, sub_dict)
                    part_lsb = current_msb
                    part_msb = current_msb + part_width - 1

                    if ps_lsb == part_lsb and ps_msb == part_msb:
                        simplified_ast = part
                        break

                    current_msb += part_width

                if simplified_ast:
                    self.assign(simplified_ast, parent_name, sub_dict)
                    return

            node_name = 'Partselect' + str(self.oper_label)
            self.oper_label += 1
            width = self.cal_width(ast)
            # self.graph.add_decl_node(node_name, 'Operator', width)
            self.graph.add_decl_node(node_name, 'Partselect', width, parent_name)

            self.graph.add_edge(parent_name, node_name)

            self.assign(ast.var, node_name, sub_dict)
            self.assign(ast.msb, node_name, sub_dict)
            self.assign(ast.lsb, node_name, sub_dict)
            return

        elif parent_type in ['Identifier', 'Pointer']:
            node_name = self.add_new_node(ast)
            self.rt_flag = 1
        elif parent_type == 'SystemCall':
            ast = self.unroll_syscall(ast)
            self.assign(ast, parent_name)
            return

        elif parent_type == 'FunctionCall':
            self.func_call(ast, parent_name)
            return
        else:
            print('ERROR, future work')
            print(ast)
            print(node_type)
            print(ast.var)
            assert False

        self.graph.add_edge(parent_name, node_name)
        if self.rt_flag == 1:
            return
        for c in ast.children():
            self.assign(c, node_name)

    def func_call(self, ast, parent_name):
        node_type = ast.get_type()
        c = list(ast.children())
        func = str(c[0])
        del c[0]
        in_list = []
        for i in c:
            in_list.append(i)
        func_list = self.func_dict[func]
        input_list = func_list[0]
        function_ast = func_list[1]

        # 1. Create the substitution dictionary
        sub_dict = dict(zip(input_list, in_list))

        # 2. Map the function's name (return variable) to the assignment target (parent_name)
        # This connects the function's output to the rest of the graph.
        sub_dict[str(function_ast.name)] = parent_name

        # 3. Process the statements inside the function's body, not the call site
        for statement in function_ast.children():
            # Only process executable statements (like Case, Assign), skip declarations
            if statement.get_type() not in ['Decl']:
                self.add_assign_edge(statement, sub_dict=sub_dict)

    def get_width_num(self, num):
        is_string = re.findall(r"[a-zA-Z]+\'*[a-z]* |'?'*", num)
        if num in ['0', '1']:
            width = 1
        elif '\'' in num:
            width = re.findall(r"(\d+)'(\w+)", num)
            width = int(width[0][0])
        elif is_string:
            width = len(num)
        else:
            print('ERROR: New Situation!')
            print(num)
            width = 0
            print(is_string)
            assert False

        return width

    def _get_ast_width(self, ast, sub_dict=None):
        node_type = ast.get_type()

        if node_type == 'Identifier':
            if sub_dict and ast.name in sub_dict:
                resolved_ast = sub_dict[ast.name]
                return self._get_ast_width(resolved_ast, sub_dict)
            if ast.name in self.graph.node_dict:
                return self.graph.node_dict[ast.name].width
            return 0

        elif node_type == 'IntConst':
            return self.get_width_num(ast.value)

        elif node_type == 'Concat':
            total_width = 0
            for part in ast.list:
                total_width += self._get_ast_width(part, sub_dict)
            return total_width

        elif node_type == 'Partselect':
            return self.cal_width(ast)

        return 0

    def eliminate_wires(self, g: Graph):
        print('----- Eliminating Wires in Graph -----')
        for name, node in self.graph.node_dict.items():
            if node.father in self.wire_set:
                # print(name)
                # input()
                self.wire_set.add(name)
        g_node = g.get_all_nodes2()
        interset = g_node & self.wire_set
        ll = len(interset)
        while (len(interset) != 0):
            pre_len = len(interset)
            g = self.eliminate_wire(g)
            g_node = g.get_all_nodes2()
            interset = g_node & self.wire_set
            post_len = len(interset)
            if pre_len == post_len:
                break
        if len(interset) != 0:
            # print('Warning: uneliminated wire: ', len(interset))
            for n in interset.copy():
                neighbor = self.graph.get_neighbors(n)
                if len(neighbor) == 0:
                    self.graph.remove_node(n)
                    interset.remove(n)

            # print('Final uneliminated wire: ', len(interset))
        node_dict = self.graph.node_dict.copy()
        self.graph = g
        self.graph.load_node_dict(node_dict)

    def eliminate_wire(self, g: Graph):
        node_set = g.get_all_nodes()
        for node in node_set:
            node_list = g.get_neighbors(node)
            if node in self.wire_set:
                self.wire_dict[node] = node_list
            else:
                self.temp_dict[node] = node_list
        g_new = Graph()
        for node, node_list in self.temp_dict.items():
            for n in node_list:
                if n in self.wire_dict.keys():
                    wire_assign = self.wire_dict[n]
                    for w in wire_assign:
                        if w:
                            g_new.add_edge(node, w)
                else:
                    g_new.add_edge(node, n)
        return g_new
